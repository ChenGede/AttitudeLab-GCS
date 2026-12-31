"""网页版 HITL 飞行场景：内置 HTTP 服务 + Three.js 三维渲染。

主界面把仿真状态喂给 update_state()，浏览器打开 http://127.0.0.1:8765
即可看到单色穿越机训练场场景（需联网加载 Three.js CDN；离线时可用
内置的 Qt 飞行场景窗口）。坐标：状态为 NED，网页内转换为 Three.js Y-up。
"""
from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_state = {"pos": [0, 0, 0], "vel": [0, 0, 0], "euler": [0, 0, 0],
          "motor": [0, 0, 0, 0], "armed": False, "on_ground": True}
_lock = threading.Lock()
_server = None
PORT = 8765


def update_state(st: dict) -> None:
    with _lock:
        _state.update({
            "pos": list(st.get("pos", (0, 0, 0))),
            "vel": list(st.get("vel", (0, 0, 0))),
            "euler": list(st.get("euler", (0, 0, 0))),
            "motor": list(st.get("motor", (0, 0, 0, 0))),
            "armed": bool(st.get("armed", False)),
            "on_ground": bool(st.get("on_ground", True)),
        })


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # 静默
        pass

    def do_GET(self):
        if self.path.startswith("/state"):
            with _lock:
                body = json.dumps(_state).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        else:
            body = _HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)


def open_scene() -> str:
    """启动服务（若未启动）并在浏览器打开场景，返回 URL。"""
    global _server
    if _server is None:
        _server = ThreadingHTTPServer(("127.0.0.1", PORT), _Handler)
        threading.Thread(target=_server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{PORT}/"
    webbrowser.open(url)
    return url


_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>HITL 飞行训练场 — AttitudeLab GCS</title>
<style>
 html,body{margin:0;height:100%;overflow:hidden;font-family:"Microsoft YaHei",sans-serif;background:#dfe5ea}
 #hud{position:fixed;left:14px;top:14px;background:rgba(20,24,28,.72);color:#f2f5f7;
  padding:10px 14px;border-radius:8px;font-size:15px;line-height:1.65;min-width:210px}
 #tip{position:fixed;left:14px;bottom:12px;color:#333;font-size:13px}
 #btns{position:fixed;right:14px;top:14px} button{margin-left:6px;padding:7px 14px;border:0;
  border-radius:8px;background:rgba(20,24,28,.72);color:#fff;cursor:pointer;font-size:14px}
 button.on{background:#f57c20}
</style></head><body>
<div id="hud"><b>HITL 飞行训练场</b><div id="info">等待数据…</div></div>
<div id="btns"><button id="bFollow" class="on">跟随</button><button id="bFpv">FPV</button><button id="bOrbit">环绕</button><button id="bTop">俯瞰</button></div>
<div id="tip">拖动旋转视角 · 滚轮缩放 · 遥控器操控飞行 · 穿门洞练手感</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
// 单色训练场: 无阴影/无纹理/MeshBasicMaterial, 全部参照物实例化批量绘制
const scene=new THREE.Scene();
scene.background=new THREE.Color(0xdfe5ea);
scene.fog=new THREE.Fog(0xdfe5ea,90,260);
const camera=new THREE.PerspectiveCamera(60,innerWidth/innerHeight,0.1,600);
const renderer=new THREE.WebGLRenderer({antialias:false,powerPreference:'high-performance'});
renderer.setPixelRatio(1);
renderer.setSize(innerWidth,innerHeight);
document.body.appendChild(renderer.domElement);
const M=c=>new THREE.MeshBasicMaterial({color:c});
// 地面 + 网格
const ground=new THREE.Mesh(new THREE.PlaneGeometry(500,500),M(0xc9d2d9));
ground.rotation.x=-Math.PI/2;scene.add(ground);
const grid=new THREE.GridHelper(400,80,0x8b98a3,0xaeb9c2);
grid.position.y=0.02;scene.add(grid);
// 停机坪
const pad=new THREE.Mesh(new THREE.CircleGeometry(4,32),M(0x59636c));
pad.rotation.x=-Math.PI/2;pad.position.y=0.04;scene.add(pad);
const ring=new THREE.Mesh(new THREE.RingGeometry(3.3,3.7,32),
 new THREE.MeshBasicMaterial({color:0xf5f7f9,side:THREE.DoubleSide}));
ring.rotation.x=-Math.PI/2;ring.position.y=0.06;scene.add(ring);
let seed=11;const rnd=()=>{seed=(seed*16807)%2147483647;return seed/2147483647;};
const dummy=new THREE.Object3D();
// 门洞赛道: 方框门(4根杆)沿椭圆赛道排布, 高度交替
const gates=[];
for(let i=0;i<12;i++){const a=i/12*Math.PI*2;
 gates.push({x:Math.cos(a)*46,z:Math.sin(a)*34,y:3+(i%3)*2.2,rot:-a});}
{
 const bar=new THREE.InstancedMesh(new THREE.BoxGeometry(1,1,1),M(0x2e353c),gates.length*4);
 let k=0;
 gates.forEach(g=>{
  const W=5,H=5,T=0.28,c=Math.cos(g.rot),s=Math.sin(g.rot);
  const parts=[[0,H/2,W+T,T],[0,-H/2,W+T,T],[-W/2,0,T,H],[W/2,0,T,H]];
  parts.forEach(pt=>{
   dummy.position.set(g.x+pt[0]*c,g.y+pt[1],g.z-pt[0]*s);
   dummy.rotation.set(0,g.rot,0);dummy.scale.set(pt[2],pt[3],T);
   dummy.updateMatrix();bar.setMatrixAt(k++,dummy.matrix);});});
 scene.add(bar);
 // 门洞支柱
 const pole=new THREE.InstancedMesh(new THREE.CylinderGeometry(0.09,0.09,1,6),M(0x59636c),gates.length*2);
 gates.forEach((g,i)=>{const c=Math.cos(g.rot),s=Math.sin(g.rot),h=g.y-2.5;
  [-2.5,2.5].forEach((off,j)=>{
   dummy.position.set(g.x+off*c,h/2,g.z-off*s);
   dummy.rotation.set(0,0,0);dummy.scale.set(1,h,1);
   dummy.updateMatrix();pole.setMatrixAt(i*2+j,dummy.matrix);});});
 scene.add(pole);
}
// 参照柱 / 方块 / 锥桶 (实例化)
function scatter(geo,color,n,fn){
 const inst=new THREE.InstancedMesh(geo,M(color),n);
 for(let i=0;i<n;i++){fn(i);dummy.updateMatrix();inst.setMatrixAt(i,dummy.matrix);}
 scene.add(inst);}
scatter(new THREE.CylinderGeometry(0.35,0.35,1,8),0x7d8894,40,()=>{
 let x,z;do{x=(rnd()-0.5)*220;z=(rnd()-0.5)*220;}while(Math.hypot(x,z)<12);
 const h=4+rnd()*10;dummy.position.set(x,h/2,z);dummy.rotation.set(0,0,0);dummy.scale.set(1,h,1);});
scatter(new THREE.BoxGeometry(1,1,1),0x9aa6b1,46,()=>{
 let x,z;do{x=(rnd()-0.5)*240;z=(rnd()-0.5)*240;}while(Math.hypot(x,z)<14);
 const w=3+rnd()*7,h=3+rnd()*14;
 dummy.position.set(x,h/2,z);dummy.rotation.set(0,rnd()*0.8,0);dummy.scale.set(w,h,w);});
scatter(new THREE.ConeGeometry(0.55,1.3,8),0x454e57,60,()=>{
 const a=rnd()*Math.PI*2,r=10+rnd()*70;
 dummy.position.set(Math.cos(a)*r,0.65,Math.sin(a)*r);
 dummy.rotation.set(0,0,0);dummy.scale.set(1,1,1);});
// 远处参照墙(判断高度/距离)
scatter(new THREE.BoxGeometry(1,1,1),0xb4bfc8,16,i=>{
 const a=i/16*Math.PI*2;
 dummy.position.set(Math.cos(a)*150,9,Math.sin(a)*150);
 dummy.rotation.set(0,-a,0);dummy.scale.set(26,18,2);});
// 四旋翼(简洁模型, 放大2.2倍)
const quad=new THREE.Group();quad.scale.set(2.2,2.2,2.2);scene.add(quad);
const body=new THREE.Mesh(new THREE.BoxGeometry(0.42,0.13,0.3),M(0x2e353c));quad.add(body);
const nose=new THREE.Mesh(new THREE.BoxGeometry(0.14,0.09,0.12),M(0xf57c20));
nose.position.x=0.27;quad.add(nose);
const d=0.45/2/Math.SQRT2,props=[];
[[d,d],[-d,-d],[d,-d],[-d,d]].forEach((mp,i)=>{
 const arm=new THREE.Mesh(new THREE.BoxGeometry(0.34,0.035,0.05),M(0x454e57));
 arm.position.set(mp[0]/2,0.02,mp[1]/2);arm.rotation.y=-Math.atan2(mp[1],mp[0]);quad.add(arm);
 const motor=new THREE.Mesh(new THREE.CylinderGeometry(0.035,0.035,0.07,8),M(0x59636c));
 motor.position.set(mp[0],0.05,mp[1]);quad.add(motor);
 const prop=new THREE.Group();prop.position.set(mp[0],0.1,mp[1]);
 const blade=new THREE.Mesh(new THREE.BoxGeometry(0.3,0.006,0.035),M(0x22272d));
 prop.add(blade);
 const disc=new THREE.Mesh(new THREE.CircleGeometry(0.15,20),
  new THREE.MeshBasicMaterial({color:0x8b98a3,transparent:true,opacity:0.25,side:THREE.DoubleSide}));
 disc.rotation.x=-Math.PI/2;prop.add(disc);
 quad.add(prop);props.push(prop);
 const led=new THREE.Mesh(new THREE.SphereGeometry(0.02,8,6),
  M(i===2?0xff3b30:(i===0?0x2ee66b:0x59636c)));
 led.position.set(mp[0],-0.02,mp[1]);quad.add(led);});
for(const sz of[-1,1]){
 const skid=new THREE.Mesh(new THREE.BoxGeometry(0.44,0.03,0.04),M(0x454e57));
 skid.position.set(0,-0.2,sz*0.13);quad.add(skid);
 for(const sx of[-1,1]){const leg=new THREE.Mesh(new THREE.BoxGeometry(0.03,0.16,0.03),M(0x454e57));
  leg.position.set(sx*0.12,-0.12,sz*0.12);quad.add(leg);}}
// 轨迹
const trailPts=[],trailGeo=new THREE.BufferGeometry();
scene.add(new THREE.Line(trailGeo,new THREE.LineBasicMaterial({color:0xf57c20})));
// 相机
let mode='follow',az=0.7,el=0.42,dist=11,dragging=false,lx=0,ly=0;
const btns={follow:bFollow,fpv:bFpv,orbit:bOrbit,top:bTop};
for(const k in btns)btns[k].onclick=()=>{mode=k;
 for(const j in btns)btns[j].classList.toggle('on',j===k);};
addEventListener('mousedown',e=>{dragging=true;lx=e.clientX;ly=e.clientY;});
addEventListener('mouseup',()=>dragging=false);
addEventListener('mousemove',e=>{if(!dragging)return;
 az-=(e.clientX-lx)*0.005;el=Math.max(0.05,Math.min(1.45,el+(e.clientY-ly)*0.005));
 lx=e.clientX;ly=e.clientY;
 if(mode==='follow'||mode==='fpv'){mode='orbit';
  for(const j in btns)btns[j].classList.toggle('on',j==='orbit');}});
addEventListener('wheel',e=>{dist=Math.max(4,Math.min(60,dist*(1+Math.sign(e.deltaY)*0.09)));});
addEventListener('resize',()=>{camera.aspect=innerWidth/innerHeight;
 camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);});
let st=null,propAng=0,lastTrail=0,hudT=0,fc=0,ft=performance.now(),fps=0;
async function poll(){try{const r=await fetch('/state');st=await r.json();}catch(e){}
 setTimeout(poll,33);}
poll();
const info=document.getElementById('info');
function animate(){requestAnimationFrame(animate);
 fc++;const now=performance.now();
 if(now-ft>500){fps=Math.round(fc*1000/(now-ft));fc=0;ft=now;}
 if(st){
  const[n,e,dd]=st.pos,[roll,pitch,yaw]=st.euler;
  quad.position.set(e,-dd+0.48,-n);
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),
        cr=Math.cos(roll),sr=Math.sin(roll);
  const R=[[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
           [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],
           [-sp,cp*sr,cp*cr]];
  const m=new THREE.Matrix4();
  m.set( R[1][0],-R[1][2], R[1][1],0,
        -R[2][0], R[2][2],-R[2][1],0,
        -R[0][0], R[0][2],-R[0][1],0, 0,0,0,1);
  quad.quaternion.setFromRotationMatrix(m);
  propAng+=0.3+Math.max(...st.motor)*2.6;
  props.forEach((p,i)=>p.rotation.y=propAng*(i<2?1:-1)+i);
  if(now-lastTrail>200&&!st.on_ground){lastTrail=now;
   trailPts.push(quad.position.clone());
   if(trailPts.length>700)trailPts.shift();
   trailGeo.setFromPoints(trailPts);}
  if(now-hudT>200){hudT=now;
   const gs=Math.hypot(st.vel[0],st.vel[1]);
   info.innerHTML=`${st.armed?'● 已解锁':'○ 未解锁'}${st.on_ground?' · 地面':''}`+
    `<br>高度 ${(-dd).toFixed(1)} m · 地速 ${gs.toFixed(1)} m/s`+
    `<br>位置 N${n.toFixed(0)} E${e.toFixed(0)}`+
    `<br>φ${(roll*57.3).toFixed(0)}° θ${(pitch*57.3).toFixed(0)}° ψ${(yaw*57.3).toFixed(0)}°`+
    `<br>电机 ${st.motor.map(v=>v.toFixed(2)).join(' / ')} · ${fps} fps`;}
  const target=quad.position;
  quad.visible=mode!=='fpv';
  if(mode==='fpv'){
   const fwd=new THREE.Vector3(1,0,0).applyQuaternion(quad.quaternion);
   const up=new THREE.Vector3(0,1,0).applyQuaternion(quad.quaternion);
   camera.position.copy(target).addScaledVector(fwd,0.9).addScaledVector(up,0.25);
   camera.up.copy(up);
   camera.lookAt(camera.position.clone().add(fwd));
  }else{
   camera.up.set(0,1,0);
   if(mode==='follow'){
    const fwd=new THREE.Vector3(Math.sin(yaw),0,-Math.cos(yaw));
    camera.position.set(target.x-fwd.x*dist,target.y+dist*0.42,target.z-fwd.z*dist);
   }else if(mode==='top'){
    camera.position.set(target.x,Math.max(46,dist*3),target.z+0.01);
   }else{
    camera.position.set(target.x+dist*Math.cos(el)*Math.sin(az),
     target.y+dist*Math.sin(el),target.z+dist*Math.cos(el)*Math.cos(az));
   }
   camera.lookAt(target.x,target.y+0.4,target.z);
  }
 }
 renderer.render(scene,camera);}
animate();
</script></body></html>
"""
