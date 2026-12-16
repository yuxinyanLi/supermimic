"""Export saved G1 HTML trajectories to MP4 on Linux, without running physics.
Use the existing project .venv. Rendering uses Mesa software OpenGL, encoding H.264.
"""
from __future__ import annotations
import argparse
import base64
import ctypes as C
import ctypes.util
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

DEFAULT=Path('/mnt/data/code_lyxy2/supermimic_ws/supermimic/logs/backflip_play/20261215_192307_102682')
W,H=1600,480
COLORS=['#c4d2ee','#ffab8c','#87b8ff','#72e7c7']
TITLES=['REFERENCE','E0 | ZERO-SHOT','E1 | FROM SCRATCH','E2 | ACTOR + WORLD MODEL']
VERTEX='''#version 300 es
layout(location=0) in vec3 vertex;
uniform vec3 pos,right,up,eye;
uniform vec4 q;
uniform vec2 scale;
out vec3 v;
void main(){vec3 p=vertex+2.*cross(q.yzw,cross(q.yzw,vertex)+q.x*vertex)+pos;
v=p;gl_Position=vec4(dot(right,p)*scale.x,dot(up,p)*scale.y,-dot(eye,p)*0.12,1.);}
'''
FRAGMENT='''#version 300 es
precision highp float;
in vec3 v; out vec4 outCol;
uniform vec3 tint,eye; uniform int mode;
void main(){if(mode==2){outCol=vec4(.23,.31,.4,1.);return;}
vec3 n=normalize(cross(dFdx(v),dFdy(v)));if(dot(n,eye)<0.)n=-n;
float d=.52+.45*dot(n,normalize(vec3(.4,-.55,1.)));
float rim=pow(1.-max(dot(eye,n),0.),3.);
vec3 color=mode==1?vec3(.17,.21,.29):mix(tint,vec3(.95),.36);
outCol=vec4(color*clamp(d,.26,1.)+tint*.20*rim+vec3(.06),1.);}
'''


def decode(s,dtype):
    import numpy as np
    return np.frombuffer(base64.b64decode(s),dtype=dtype)


class Renderer:
    def __init__(self,parts):
        import numpy as np
        mesa=Path('/usr/share/glvnd/egl_vendor.d/50_mesa.json')
        if not mesa.is_file():
            raise RuntimeError('Mesa EGL vendor file missing. No package was installed. Send this error for another export route.')
        os.environ.update(EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='true',
                          __EGL_VENDOR_LIBRARY_FILENAMES=str(mesa),LP_NUM_THREADS='2')
        self.egl=C.CDLL(ctypes.util.find_library('EGL') or 'libEGL.so.1')
        self.gl=C.CDLL(ctypes.util.find_library('GLESv2') or 'libGLESv2.so.2')
        def bind(lib,name,restype,args):
            f=getattr(lib,name)
            f.restype=restype
            f.argtypes=args
            return f
        self.bind=bind
        void=C.c_void_p
        ip=C.POINTER(C.c_int)
        self.display=bind(self.egl,'eglGetDisplay',void,[void])(None)
        assert bind(self.egl,'eglInitialize',C.c_uint,[void,ip,ip])(self.display,None,None),'eglInitialize failed'
        conf=void()
        count=C.c_int()
        attrs=(C.c_int*15)(0x3033,1,0x3040,64,0x3024,8,0x3023,8,0x3022,8,0x3021,8,0x3025,24,0x3038)
        assert bind(self.egl,'eglChooseConfig',C.c_uint,[void,ip,C.POINTER(void),C.c_int,ip])(self.display,attrs,C.byref(conf),1,C.byref(count)) and count.value
        self.ctx=bind(self.egl,'eglCreateContext',void,[void,void,void,ip])(self.display,conf,None,(C.c_int*3)(0x3098,3,0x3038))
        self.surface=bind(self.egl,'eglCreatePbufferSurface',void,[void,void,ip])(self.display,conf,(C.c_int*5)(0x3057,W,0x3056,H,0x3038))
        assert bind(self.egl,'eglMakeCurrent',C.c_uint,[void,void,void,void])(self.display,self.surface,self.surface,self.ctx),'eglMakeCurrent failed'
        U,I,F=C.c_uint,C.c_int,C.c_float
        defs={'glCreateProgram':(U,[]),'glCreateShader':(U,[U]),'glShaderSource':(None,[U,I,C.POINTER(C.c_char_p),ip]),
        'glCompileShader':(None,[U]),'glGetShaderiv':(None,[U,U,ip]),'glGetShaderInfoLog':(None,[U,I,ip,void]),
        'glAttachShader':(None,[U,U]),'glLinkProgram':(None,[U]),'glGetProgramiv':(None,[U,U,ip]),
        'glGetProgramInfoLog':(None,[U,I,ip,void]),'glUseProgram':(None,[U]),'glGetUniformLocation':(I,[U,C.c_char_p]),
        'glGenVertexArrays':(None,[I,C.POINTER(U)]),'glBindVertexArray':(None,[U]),
        'glGenBuffers':(None,[I,C.POINTER(U)]),'glBindBuffer':(None,[U,U]),'glBufferData':(None,[U,C.c_ssize_t,void,U]),
        'glEnableVertexAttribArray':(None,[U]),'glVertexAttribPointer':(None,[U,I,U,C.c_ubyte,I,void]),
        'glEnable':(None,[U]),'glClearColor':(None,[F,F,F,F]),'glClear':(None,[U]),'glViewport':(None,[I,I,I,I]),
        'glScissor':(None,[I,I,I,I]),'glUniform3f':(None,[I,F,F,F]),'glUniform4f':(None,[I,F,F,F,F]),
        'glUniform2f':(None,[I,F,F]),'glUniform1i':(None,[I,I]),'glDrawElements':(None,[U,I,U,void]),
        'glDrawArrays':(None,[U,I,I]),'glReadPixels':(None,[I,I,I,I,U,U,void]),'glGetError':(U,[]),
        'glGetString':(C.c_char_p,[U]),'glFinish':(None,[])}
        for name,(ret,args) in defs.items():
            setattr(self,name,bind(self.gl,name,ret,args))
        print('[RENDERER]',self.glGetString(0x1F01).decode(),flush=True)
        self.program=self.glCreateProgram()
        for ty,text in [(0x8B31,VERTEX),(0x8B30,FRAGMENT)]:
            sh=self.glCreateShader(ty)
            text=C.c_char_p(text.encode())
            self.glShaderSource(sh,1,C.byref(text),None)
            self.glCompileShader(sh)
            ok=C.c_int()
            self.glGetShaderiv(sh,0x8B81,C.byref(ok))
            if not ok.value:
                log=C.create_string_buffer(4096)
                self.glGetShaderInfoLog(sh,4096,None,log)
                raise RuntimeError(log.value.decode())
            self.glAttachShader(self.program,sh)
        self.glLinkProgram(self.program)
        ok=C.c_int()
        self.glGetProgramiv(self.program,0x8B82,C.byref(ok))
        if not ok.value:
            log=C.create_string_buffer(4096)
            self.glGetProgramInfoLog(self.program,4096,None,log)
            raise RuntimeError(log.value.decode())
        self.glUseProgram(self.program)
        self.u={k:self.glGetUniformLocation(self.program,k.encode()) for k in ['pos','q','scale','right','up','eye','mode','tint']}
        self.mesh=[]
        for p in parts:
            v=decode(p['v'],'<i2').astype('float32')/10000
            f=decode(p['f'],'<u4')
            self.mesh.append((self.vao(v,f),len(f),p['i'],p['dark']))
        grid=[]
        for i in np.arange(-5,5.1,.5):grid.extend([-5,i,0,5,i,0,i,-5,0,i,5,0])
        self.grid=self.vao(np.array(grid,dtype='float32'))
        self.grid_n=len(grid)//3
        self.glEnable(0x0B71)
        self.glEnable(0x0C11)
        self.glClearColor(.075,.10,.15,1)
        self.pixels=np.empty((H,W,4),dtype='uint8')

    def vao(self,v,f=None):
        vao=C.c_uint()
        self.glGenVertexArrays(1,C.byref(vao))
        self.glBindVertexArray(vao.value)
        for target,arr in [(0x8892,v),(0x8893,f)]:
            if arr is None:continue
            buf=C.c_uint()
            self.glGenBuffers(1,C.byref(buf))
            self.glBindBuffer(target,buf.value)
            self.glBufferData(target,arr.nbytes,arr.ctypes.data,0x88E4)
        self.glEnableVertexAttribArray(0)
        self.glVertexAttribPointer(0,3,0x1406,0,0,None)
        return vao.value

    def frame(self,poses,k,pelvis,angle):
        from PIL import Image
        ax,ay=math.cos(angle),math.sin(angle)
        tilt=.11
        s,t=math.sin(tilt),math.cos(tilt)
        self.glUniform3f(self.u['right'],ax,ay,0)
        self.glUniform3f(self.u['up'],-ay*s,ax*s,t)
        self.glUniform3f(self.u['eye'],ay*t,-ax*t,s)
        width=W//4
        self.glUniform2f(self.u['scale'],2/2.12,2/2.55)
        for i,p in enumerate(poses):
            p=p[min(k,len(p)-1)]
            px,py=p[pelvis,:2]
            self.glScissor(i*width,0,width,H)
            self.glViewport(i*width,0,width,H)
            self.glClear(0x00004000|0x00000100)
            c=COLORS[i]
            self.glUniform3f(self.u['tint'],*[int(c[j:j+2],16)/255 for j in (1,3,5)])
            self.glUniform1i(self.u['mode'],2)
            self.glUniform4f(self.u['q'],1,0,0,0)
            self.glUniform3f(self.u['pos'],round(px*2)/2-px,round(py*2)/2-py,-.9)
            self.glBindVertexArray(self.grid)
            self.glDrawArrays(1,0,self.grid_n)
            for vao,n,body,dark in self.mesh:
                pose=p[body]
                self.glBindVertexArray(vao)
                self.glUniform3f(self.u['pos'],pose[0]-px,pose[1]-py,pose[2]-.9)
                self.glUniform4f(self.u['q'],*pose[3:])
                self.glUniform1i(self.u['mode'],int(dark))
                self.glDrawElements(4,n,0x1405,None)
        self.glReadPixels(0,0,W,H,0x1908,0x1401,self.pixels.ctypes.data)
        err=self.glGetError()
        if err:raise RuntimeError(f'OpenGL error {err}')
        return Image.fromarray(self.pixels[::-1,:,:3].copy())

    def close(self):
        self.bind(self.egl,'eglMakeCurrent',C.c_uint,[C.c_void_p]*4)(self.display,None,None,None)
        self.bind(self.egl,'eglDestroySurface',C.c_uint,[C.c_void_p]*2)(self.display,self.surface)
        self.bind(self.egl,'eglDestroyContext',C.c_uint,[C.c_void_p]*2)(self.display,self.ctx)
        self.bind(self.egl,'eglTerminate',C.c_uint,[C.c_void_p])(self.display)


def font(size):
    from PIL import ImageFont
    for path in ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf']:
        if Path(path).is_file():return ImageFont.truetype(path,size)
    return ImageFont.load_default()


def chart(clip,fonts):
    from PIL import Image,ImageDraw
    im=Image.new('RGB',(W,200),'#111a28')
    d=ImageDraw.Draw(im)
    high=max(.1,max(max(a['cm']) for a in clip['arms']))*1.05
    X=lambda k:65+(W-100)*k/(clip['n']-1)
    Y=lambda v:145-v/high*100
    d.text((20,8),'Body position error (cm) | recorded pre-action states',font=fonts[0],fill='#d8e2ef')
    for j in range(4):
        value=j*high/3
        y=Y(value)
        d.line((65,y,W-35,y),fill='#2d3b4f')
        d.text((7,y-9),f'{value:.1f}',fill='#b5c5db',font=fonts[1])
    for i,a in enumerate(clip['arms']):
        d.line([(X(k),Y(v)) for k,v in enumerate(a['cm'])],fill=COLORS[i+1],width=2)
    if clip['arms'][0]['failed']:
        x=X(clip['arms'][0]['steps']-1)
        d.line((x,40,x,150),fill=COLORS[1],width=2)
    d.text((20,172),'Each view follows its own pelvis. E0 freezes at termination. One rollout per clip per policy.',font=fonts[1],fill='#a9bdd5')
    return im


def export(clip,data,renderer,folder,ffmpeg,preview=False):
    import numpy as np
    from PIL import Image,ImageDraw
    fonts=[font(19),font(16),font(25)]
    B=len(data['names'])
    poses=[decode(clip['ref'],'<f4').reshape(-1,B,7)]+[decode(a['poses'],'<f4').reshape(-1,B,7) for a in clip['arms']]
    if len(poses[0])!=clip['n'] or any(len(poses[i+1])!=a['steps'] for i,a in enumerate(clip['arms'])):
        raise RuntimeError('Saved trajectory lengths mismatch')
    if any(not np.isfinite(p).all() for p in poses):raise RuntimeError('Non-finite poses')
    pelvis=data['names'].index('pelvis')
    p=poses[0]
    vec=p[-1,pelvis,:2]-p[0,pelvis,:2]
    angle=math.atan2(vec[1],vec[0])-.15
    graph=chart(clip,fonts)
    canvas_h=H+310
    def frame(k):
        im=Image.new('RGB',(W,canvas_h),'#10151e')
        im.paste(renderer.frame(poses,k,pelvis,angle),(0,100))
        im.paste(graph,(0,H+110))
        d=ImageDraw.Draw(im)
        label='90_19 | RUN-UP BACKFLIP' if '90' in clip['name'] else '85_14 | MULTIPLE BACKFLIPS'
        d.text((15,9),label,fill='#edf5ff',font=fonts[2])
        d.text((W-350,14),f'{k/50:05.2f} s   |   frame {k+1}/{clip["n"]}',fill='#edf5ff',font=fonts[0])
        for i in range(4):
            x=i*W//4+15
            d.text((x,45),TITLES[i],fill=COLORS[i],font=fonts[0])
            if i:
                a=clip['arms'][i-1]
                idx=min(k,a['steps']-1)
                stop=a['failed'] and k>=a['steps']-1
                detail=('STOP: '+','.join(a['termination_reasons'])) if stop else f'error {a["cm"][idx]:.2f} cm'
                d.text((x,73),detail,fill=COLORS[i],font=fonts[1])
                if stop:
                    d.rounded_rectangle((x+25,305,x+W//4-55,350),radius=7,fill='#352224')
                    d.text((x+45,315),'TRACKING STOPPED',fill='#ffb49d',font=fonts[0])
            if i:d.line((i*W//4,38,i*W//4,H+100),fill='#394557',width=2)
        x=65+(W-100)*k/(clip['n']-1)
        d.line((x,H+150,x,H+265),fill='white',width=2)
        return im
    first=frame(0)
    first.save(folder/(clip['name']+'_preview.png'))
    if preview:
        frame(min(clip['n']-1,clip['arms'][0]['steps']+20)).save(folder/(clip['name']+'_termination.png'))
        print('[PREVIEW]',clip['name'],flush=True)
        return
    out=folder/(clip['name']+'_E012.mp4')
    log=folder/(clip['name']+'_encode.log')
    temp=out.with_suffix('.partial.mp4')
    cmd=[ffmpeg,'-hide_banner','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W}x{canvas_h}','-r','25','-i','pipe:0','-an','-c:v','libx264','-threads','2',
         '-preset','veryfast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
    with log.open('xb') as f:
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=f)
        try:
            indices=list(range(0,clip['n'],2))
            if indices[-1]!=clip['n']-1:indices.append(clip['n']-1)
            last=None
            for j,k in enumerate(indices):
                last=frame(k).tobytes()
                proc.stdin.write(last)
                if j%100==0:print(f'[RENDER] {clip["name"]} {j+1}/{len(indices)} frames',flush=True)
            for _ in range(50):proc.stdin.write(last)
            proc.stdin.close()
            if proc.wait():raise RuntimeError(log.read_text())
        except BaseException:
            if proc.poll() is None:proc.terminate()
            proc.wait()
            raise
    if temp.stat().st_size<1000:raise RuntimeError('Empty video')
    temp.rename(out)
    print('[MP4]',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=DEFAULT)
    p.add_argument('--preview-only',action='store_true',help='Export two preview images per clip for checking')
    args=p.parse_args()
    run=args.run.resolve()
    htmls=sorted(run.glob('G1_Play_*.html'))
    if not htmls:raise SystemExit('No G1_Play HTML in '+str(run))
    source=htmls[-1]
    data=json.JSONDecoder().raw_decode(source.read_text(encoding='utf-8').split('const data=',1)[1])[0]
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            raise SystemExit('No existing ffmpeg or imageio_ffmpeg found. Send this message. Nothing installed.')
    encoders=subprocess.check_output([ffmpeg,'-hide_banner','-encoders'],stderr=subprocess.STDOUT,text=True)
    if 'libx264 ' not in encoders:raise SystemExit('Existing ffmpeg does not provide libx264')
    folder=run/('mp4_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(exist_ok=False)
    print('[OUTPUT]',folder,flush=True)
    print('[SOURCE]',source,flush=True)
    renderer=Renderer(data['parts'])
    try:
        for clip in sorted(data['clips'],key=lambda c:c['n']):
            export(clip,data,renderer,folder,ffmpeg,args.preview_only)
    finally:renderer.close()
    print('[DONE] Saved trajectory replay. No new physics or policy inference.',flush=True)
    if not args.preview_only:
        print('[WINDOWS CMD]')
        print('scp cx@100.114.139.82:'+str(folder)+'/*.mp4 "%USERPROFILE%\\Downloads"')
        print('explorer "%USERPROFILE%\\Downloads"')


if __name__=='__main__':
    main()
