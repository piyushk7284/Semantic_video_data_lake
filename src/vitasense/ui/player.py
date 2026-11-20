"""Client-side clip player: original file + [start,end] window + canvas bbox overlay (no re-encode).

The <video> element is created lazily (on click, or immediately when autoplay=True) so a page of
result cards costs only a poster image each.
"""
from __future__ import annotations

import json

import streamlit as st

_TPL = r"""<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;height:100%;background:#000;font-family:-apple-system,Segoe UI,Roboto,sans-serif;overflow:hidden}
#w{position:relative;width:100%;height:100%;background:#000;border-radius:10px;overflow:hidden}
video,#poster{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000}
#cv{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
#play{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);width:54px;height:54px;border-radius:50%;
 background:rgba(79,70,229,.92);border:0;cursor:pointer;color:#fff;font-size:20px;box-shadow:0 4px 18px rgba(0,0,0,.5)}
#tag{position:absolute;left:8px;top:8px;font-size:11px;font-weight:600;color:#fff;background:rgba(10,11,14,.72);
 padding:3px 8px;border-radius:5px;border:1px solid #2d3345}
#jump{position:absolute;left:8px;bottom:46px;font-size:11px;color:#fff;background:rgba(79,70,229,.85);border:0;border-radius:5px;padding:3px 8px;cursor:pointer;display:none}
#w:hover #jump{display:block}
#win{position:absolute;right:8px;top:8px;font-size:11px;color:#cbd5e1;background:rgba(10,11,14,.72);padding:3px 8px;border-radius:5px}
</style></head><body><div id="w"><img id="poster"><canvas id="cv"></canvas>
<button id="play" aria-label="Play">&#9654;</button><button id="jump">Jump to source</button><div id="tag"></div><div id="win"></div></div>
<script>
const P=__PARAMS__;let v=null;
const w=document.getElementById('w'),cv=document.getElementById('cv'),ctx=cv.getContext('2d'),pst=document.getElementById('poster');
window.__bbDrawn=0;window.__bbT=null;
if(P.poster)pst.src=P.poster;else pst.style.display='none';
pst.addEventListener('load',()=>draw());
const T0=(P.poster_t!=null)?P.poster_t:P.start;   // the clip time the poster frame shows: the boxes drawn on it belong to that time
document.getElementById('tag').textContent=P.label||'';document.getElementById('tag').style.display=P.label?'':'none';
if(P.full)document.getElementById('win').style.display='none';else {const W=P.win||[P.start,P.end];document.getElementById('win').textContent=W[0].toFixed(1)+'s - '+W[1].toFixed(1)+'s';}
// boxes active at time t (every timeline segment covering t; single static bbox as fallback).
const TL=(P.timeline||[]).filter(s=>s&&s.bbox&&s.bbox.length>=4);
function boxesAt(t){
  if(!TL.length)return P.bbox?[P.bbox]:[];
  const a=TL.filter(s=>t>=s.start_ts-0.1&&t<=s.end_ts+0.1).map(s=>s.bbox);
  if(a.length)return a;  // in the padded context before/after the event: hold the nearest box (always: a result clip never plays without a box)
  let best=null,bd=1e9;for(const s of TL){const d=t<s.start_ts?s.start_ts-t:t-s.end_ts;if(d<bd){bd=d;best=s;}}
  return best?[best.bbox]:[];}
function rect(){const W=cv.clientWidth,H=cv.clientHeight;
  // the picture is letterboxed (object-fit:contain) inside the player: boxes are relative to the PICTURE, the video's or, before it loads, the poster's
  let vw=v&&v.videoWidth,vh=v&&v.videoHeight;
  if(!vw&&P.poster&&pst.naturalWidth){vw=pst.naturalWidth;vh=pst.naturalHeight;}
  if(!vw)return{x:0,y:0,w:W,h:H};const r=Math.min(W/vw,H/vh);return{x:(W-vw*r)/2,y:(H-vh*r)/2,w:vw*r,h:vh*r};}
function draw(){
  const d=window.devicePixelRatio||1;if(cv.width!==cv.clientWidth*d){cv.width=cv.clientWidth*d;cv.height=cv.clientHeight*d;}
  ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,cv.clientWidth,cv.clientHeight);
  const t=v?v.currentTime:T0;const bs=(!v&&P.poster_boxes===false)?[]:boxesAt(t);window.__bbT=t;window.__bbDrawn=bs.length;
  const r=rect();
  for(const b of bs){const x=r.x+b[0]*r.w,y=r.y+b[1]*r.h,bw=(b[2]-b[0])*r.w,bh=(b[3]-b[1])*r.h;
    ctx.lineWidth=2.5;ctx.strokeStyle='#10b981';ctx.shadowColor='rgba(0,0,0,.7)';ctx.shadowBlur=4;ctx.strokeRect(x,y,bw,bh);
    ctx.shadowBlur=0;ctx.fillStyle='rgba(16,185,129,.12)';ctx.fillRect(x,y,bw,bh);
    if(P.box_label){ctx.font='600 12px sans-serif';const tw=ctx.measureText(P.box_label).width+10,ty=Math.max(y-18,0);
      ctx.fillStyle='#10b981';ctx.fillRect(x,ty,tw,18);ctx.fillStyle='#04120c';ctx.fillText(P.box_label,x+5,ty+13);}}}
function pauseOthers(){try{for(const f of window.parent.document.querySelectorAll('iframe')){try{const o=f.contentWindow.__video;if(o&&o!==v&&!o.paused)o.pause();}catch(e){}}}catch(e){}}
function start(){
  if(v)return;document.getElementById('play').style.display='none';
  v=document.createElement('video');v.preload='metadata';v.controls=true;v.playsInline=true;v.muted=!!P.muted;
  v.src=P.src;w.insertBefore(v,cv);
  v.addEventListener('loadedmetadata',()=>{v.currentTime=P.full?0:P.start;pst.style.display='none';draw();if(P.autoplay)v.play().catch(()=>{});});
  v.addEventListener('timeupdate',()=>{if(!P.full&&v.currentTime>=P.end&&!v.paused){v.pause();v.currentTime=P.end;}});
  v.addEventListener('play',()=>{if(!P.full&&v.currentTime>=P.end-0.05)v.currentTime=P.start;pauseOthers();rv();});
  v.addEventListener('seeked',draw);v.addEventListener('pause',draw);
  function rv(){if('requestVideoFrameCallback' in v){const f=()=>{draw();if(!v.paused)v.requestVideoFrameCallback(f);};v.requestVideoFrameCallback(f);}else requestAnimationFrame(function a(){draw();if(!v.paused)requestAnimationFrame(a);});}
  window.__video=v;}
document.getElementById('play').onclick=start;window.addEventListener('resize',draw);
window.__start=start;
if(P.vid&&P.full){window.__srcName=P.vid;window.__seek=t=>{start();const go=()=>{v.currentTime=t;v.play().catch(()=>{})};if(v.readyState>=1)go();else v.addEventListener('loadedmetadata',go,{once:true});};}
const jb=document.getElementById('jump');
if(P.jump){jb.onclick=()=>{for(const f of window.parent.document.querySelectorAll('iframe')){try{const w2=f.contentWindow;if(w2.__seek&&w2.__srcName===P.vid){w2.__seek(P.start);f.scrollIntoView({behavior:'smooth',block:'center'});}}catch(e){}}};}
draw();if(P.autoplay||P.eager)start();
</script></body></html>"""


def render(src: str, start: float, end: float, timeline=None, bbox=None, poster: str = "",
           label: str = "", box_label: str = "", height: int = 300, autoplay: bool = False,
           full: bool = False, eager: bool = False, vid: str = "", jump: bool = False, poster_t: float | None = None, poster_boxes: bool = True, win: tuple | None = None) -> None:
    """Embed a lazy clip player. `timeline` = [{start_ts,end_ts,bbox:[x1,y1,x2,y2] normalised}].
    `poster_t` = the player-clock time of the poster frame (default `start`); the poster's boxes are those of that time.
    `win` = (start, end) shown in the overlay: the position in the SOURCE video. A result plays its own cut file whose clock starts at 0, so without it every
    same-length result reads "0.0s - 22.5s" and different moments look like duplicates.
    `poster_boxes=False` when the poster is not a frame of the video (an evidence crop): no boxes on it until the video loads."""
    params = dict(src=src, start=float(start), end=float(max(end, start + 0.5)) if not full else 1e9, timeline=timeline or [],
                  bbox=bbox, poster=poster, label=label, box_label=box_label, autoplay=autoplay,
                  full=full, eager=eager, vid=vid, jump=jump, poster_t=poster_t, poster_boxes=poster_boxes,
                  win=[float(win[0]), float(win[1])] if win else None)
    html = _TPL.replace("__PARAMS__", json.dumps(params).replace("</", "<\\/"))
    if hasattr(st, "iframe"):  # components.v1.html is deprecated
        st.iframe(html, height=height)
    else:  # pragma: no cover
        import streamlit.components.v1 as components
        components.html(html, height=height)
