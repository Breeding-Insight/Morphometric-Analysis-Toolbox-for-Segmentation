"""Inline Streamlit v2 drawing surface; emits complete operations, not previews."""
import base64
import json
import streamlit as st
from .project import png

# What each tool is for, then how to use it. Shown above the canvas.
HINTS = {
    'Threshold': 'Magenta marks pixels {side} than the threshold. Click a region to preview it, then press Enter or '
                 'use Add in Objects (or switch straight to Draw & edit / Touch up). '
                 'Shift-click the selected object to add its magenta border.',
    'Color picker': 'Click inside the region to sample its color. Shift-click nearby background to refine the '
                    'selection. Adjust Color tolerance, then press Enter or use Add in Objects.',
    'Fine color': 'Touch up: click a discolored spot to add it directly to the selected object. Each click builds on '
                  'the last; Alt-click cuts. Adjust Fine tolerance if needed.',
    'SAM 3': 'Click an object to preview SAM 3\'s outline. Click again to include more of it; Alt-click (Option) '
             'or right-click background to leave out. Enter adds the object, Backspace removes the last point, '
             'and Esc clears the points.',
    'Smart box': 'In a zoom region, click the image or Run on zoom region to segment the whole zoom; otherwise drag '
                 'a box around one object with a little background inside.',
    'Flash fill': 'Click an object to fill its holes up to the size limit, or click inside one hole to fill just '
                  'that hole, whatever its size.',
    'Polygon': 'Click points around the region to add to the selected object (or start a new one when none is '
               'selected). Alt cuts. Click the first point, double-click, or press Enter to finish. '
               'Backspace removes the last point.',
    'Rectangle': 'Drag a box to add to the selected object (or start a new one when none is selected). Alt cuts.',
    'Brush': 'Touch up: paint missing pixels onto the selected object, or start a new object when none is '
             'selected. The circle shows the brush size.',
    'Eraser': 'Touch up: paint over extra pixels to remove them from the selected object, or from any object '
              'when none is selected.',
    'Select': 'Click an object to select it for touch-ups, or click empty space to deselect.',
    'Crop': 'Drag over the area to keep. The image and every label are cropped together.',
    'Open detail': 'Click an object or an empty area to open its full-resolution pixels, then annotate.',
    'Zoom region': 'Drag to select original pixels. Release at the SAM 3 stop, or hold briefly and keep dragging '
                   'for a larger region.',
}

JS = r'''
export default function({data, parentElement, setTriggerValue}) {
 const $=s=>parentElement.querySelector(s);
 const canvas=$('canvas'), ctx=canvas.getContext('2d');
 const stage=$('[data-stage]'), busyEl=$('[data-busy]');
 const bar=$('[data-threshold]'), range=$('[data-range]'), value=$('[data-value]'), mode=$('[data-mode]');
 const auto=$('[data-auto]'), finish=$('[data-finish]');
 const snapBar=$('[data-sam-snap]'), snapRange=$('[data-snap-range]'), snapOut=$('[data-snap-value]');
 const snapNote=$('[data-snap-note]'), snapReset=$('[data-snap-reset]');
 const tool=data.tool, W=data.width, H=data.height, TH=data.threshold, green=TH.channel==='excess_green';
 const samSide=data.sam_side;
 const nativeSize=data.native_size;
 let dragBox=null, holdTimer=null;
 function clearHold(){clearTimeout(holdTimer);holdTimer=null;}
 function zoomDrag(){
  const start=down.p, end=hover;
  const anchor=[], sizes=[], signs=[];
  for(const [axis,work] of [W,H].entries()){
   const scale=nativeSize[axis]/work;
   const a=Math.floor(start[axis]), b=Math.floor(end[axis]);
   const low=Math.round(Math.min(a,b)*scale), high=Math.round((Math.max(a,b)+1)*scale);
   signs.push(b>=a?1:-1);
   anchor.push(b>=a?low:high-1);
   sizes.push(high-low);
  }
  if(!down.extended && Math.max(...sizes)>=samSide){
   if(holdTimer===null)holdTimer=setTimeout(()=>{
    holdTimer=null;
    if(down && !down.pan){down.extended=true;zoomDrag();request();}
   },350);
  }else clearHold();
  const endPixel=sizes.map((n,i)=>anchor[i]+signs[i]*((down.extended?n:Math.min(n,samSide))-1));
  dragBox={anchor,end:endPixel,sizes:endPixel.map((v,i)=>Math.abs(v-anchor[i])+1)};
  const lo=anchor.map((v,i)=>Math.min(v,endPixel[i]));
  const hi=anchor.map((v,i)=>Math.max(v,endPixel[i])+1);
  points=[lo,hi].map(p=>[p[0]*W/nativeSize[0],p[1]*H/nativeSize[1]]);
 }
 const clickTools=['Open detail','Threshold','Color picker','Fine color','SAM 3','Flash fill','Select'];
 // SAM 3 clicks are prompt points, never selections, so hovering an object does not highlight it.
 const pickTools=clickTools.filter(t=>t!=='SAM 3');
 const sam=data.sam, thPick=data.threshold_pick;
 const snapSource=tool==='SAM 3'?sam:null;
 // Per-element cache that survives reruns: view, decoded image, threshold grid.
 const store=parentElement._store||(parentElement._store={});
 let points=[], down=null, hover=null, space=false, dead=false, busy=false, frame=0, cutoff=TH.cutoff, snapVal=snapSource?.snap||0, thCleared=false;
 function setBusy(on){busy=on;if(busyEl)busyEl.hidden=!on;if(stage)stage.classList.toggle('is-busy',on);}
 setBusy(false);
 let zoom=1, panX=0, panY=0;
 if(store.view && store.view.image===data.image_id)({zoom,x:panX,y:panY}=store.view);
 const remember=()=>{store.view={image:data.image_id,zoom,x:panX,y:panY};};
 const dpr=window.devicePixelRatio||1, cssWidth=canvas.clientWidth||parentElement.clientWidth||900;
 canvas.width=Math.round(cssWidth*dpr);
 canvas.height=Math.round(Math.min(700,Math.max(420,cssWidth*H/W))*dpr);
 const fit=Math.min(canvas.width/W,canvas.height/H);
 const ratio=()=>canvas.width/(canvas.getBoundingClientRect().width||canvas.width);
 let image=store.image && store.image.key===data.image_key ? store.image.el : null;
 if(!image){image=new Image();image.src=data.image;store.image={key:data.image_key,el:image};}
 const overlay=new Image();
 const snapCost=snapSource?.cost||null;
 const preview=data.color_pick?.preview||(tool==='Threshold'?thPick?.preview:(snapCost?null:sam?.preview));
 const previewImage=preview?new Image():null;

 function getSnapCost(){
  if(!snapCost)return null;
  if(store.snapCost&&store.snapCost.key===snapCost.key)return store.snapCost;
  const bin=atob(snapCost.rle), arr=new Uint8Array(snapCost.w*snapCost.h);
  for(let i=0,p=0;i<bin.length;i+=3){
   const n=bin.charCodeAt(i)|(bin.charCodeAt(i+1)<<8), v=bin.charCodeAt(i+2);
   arr.fill(v,p,p+n);p+=n;
  }
  const c=document.createElement('canvas');c.width=snapCost.w;c.height=snapCost.h;
  const cc=c.getContext('2d'), img=cc.createImageData(snapCost.w,snapCost.h), d=img.data;
  for(let i=0;i<d.length;i+=4){d[i]=251;d[i+1]=191;d[i+2]=36;}
  store.snapCost={key:snapCost.key,x:snapCost.x,y:snapCost.y,arr,canvas:c,ctx:cc,img,drawn:-1};
  return store.snapCost;
 }
 function renderSnap(sc){
  if(sc.drawn!==snapVal){
   sc.drawn=snapVal;
   const d=sc.img.data, arr=sc.arr;
   for(let j=0,i=3;j<arr.length;j++,i+=4)d[i]=arr[j]<=snapVal?190:0;
   sc.ctx.putImageData(sc.img,0,0);
  }
  return sc.canvas;
 }
 const hits=data.shapes.map(s=>{const p=new Path2D();
  for(const path of s.paths){if(!path.length)continue;p.moveTo(...path[0]);for(let i=1;i<path.length;i++)p.lineTo(...path[i]);p.closePath();}
  return p;});
 const tester=document.createElement('canvas').getContext('2d');
 function objectAt(p){if(!p)return -1;for(let i=hits.length-1;i>=0;i--)if(tester.isPointInPath(hits[i],p[0],p[1],'evenodd'))return i;return -1;}
 function point(e){const r=canvas.getBoundingClientRect(),k=canvas.width/r.width,s=fit*zoom;
  return [Math.max(0,Math.min(W-1,((e.clientX-r.left)*k-panX)/s)),Math.max(0,Math.min(H-1,((e.clientY-r.top)*k-panY)/s))];}

 // Threshold preview values match what Python saves: OpenCV's fixed-point gray for brightness, and
 // (2G - R - B + 510) >> 2 for greenness (vision.greenness).
 function grid(){
  if(store.grid && store.grid.key===data.image_key && store.grid.green===green)return store.grid;
  const s=Math.min(1,2048/Math.max(W,H)), w=Math.max(1,Math.round(W*s)), h=Math.max(1,Math.round(H*s));
  const off=document.createElement('canvas');off.width=w;off.height=h;
  const c=off.getContext('2d',{willReadFrequently:true});c.imageSmoothingEnabled=false;c.drawImage(image,0,0,w,h);
  const px=c.getImageData(0,0,w,h).data, gray=new Uint8Array(w*h);
  if(green)for(let i=0,j=0;j<gray.length;i+=4,j++)gray[j]=(2*px[i+1]-px[i]-px[i+2]+510)>>2;
  else for(let i=0,j=0;j<gray.length;i+=4,j++)gray[j]=(px[i]*9798+px[i+1]*19235+px[i+2]*3735+16384)>>15;
  const tint=document.createElement('canvas');tint.width=w;tint.height=h;
  store.grid={key:data.image_key,green,w,h,gray,bin:new Uint8Array(w*h),seen:new Uint32Array(w*h),stamp:0,
   used:new Uint8Array(w*h),tint,cut:null,dark:null,labels:null,region:null,paint:document.createElement('canvas')};
  return store.grid;
 }
 function threshold(g){
  const labels=overlay.complete&&overlay.naturalWidth?overlay:null;
  if(g.cut===cutoff&&g.dark===TH.darker&&(g.labels===labels||!labels))return;
  if(labels&&g.labels!==labels){
   // Labeled pixels are never picked again, matching the exclusion Python applies.
   const c=document.createElement('canvas');c.width=g.w;c.height=g.h;
   const x=c.getContext('2d',{willReadFrequently:true});x.imageSmoothingEnabled=false;x.drawImage(labels,0,0,g.w,g.h);
   const a=x.getImageData(0,0,g.w,g.h).data;for(let j=0;j<g.used.length;j++)g.used[j]=a[j*4+3]?1:0;
   g.labels=labels;}
  g.cut=cutoff;g.dark=TH.darker;g.region=null;
  const t=g.tint.getContext('2d'), img=t.createImageData(g.w,g.h), d=img.data;
  for(let j=0,i=0;j<g.gray.length;j++,i+=4){
   const on=!g.used[j]&&(TH.darker?g.gray[j]<=cutoff:g.gray[j]>cutoff);g.bin[j]=on?1:0;
   if(on){d[i]=217;d[i+1]=70;d[i+2]=239;d[i+3]=125;}}
  t.putImageData(img,0,0);
 }
 // The 4-connected region under the pointer: what a click will pick.
 function regionAt(g,p){
  const gx=Math.min(g.w-1,Math.floor(p[0]*g.w/W)), gy=Math.min(g.h-1,Math.floor(p[1]*g.h/H)), start=gy*g.w+gx;
  if(!g.bin[start])return null;
  if(g.region && g.seen[start]===g.region.stamp)return g.region;
  const stamp=++g.stamp, seen=g.seen, bin=g.bin, w=g.w, h=g.h, stack=[start], list=[];
  let x1=gx,x2=gx,y1=gy,y2=gy;seen[start]=stamp;
  while(stack.length){const q=stack.pop(), qx=q%w, qy=(q-qx)/w;list.push(q);
   if(qx<x1)x1=qx;if(qx>x2)x2=qx;if(qy<y1)y1=qy;if(qy>y2)y2=qy;
   if(qx>0&&bin[q-1]&&seen[q-1]!==stamp){seen[q-1]=stamp;stack.push(q-1);}
   if(qx<w-1&&bin[q+1]&&seen[q+1]!==stamp){seen[q+1]=stamp;stack.push(q+1);}
   if(qy>0&&bin[q-w]&&seen[q-w]!==stamp){seen[q-w]=stamp;stack.push(q-w);}
   if(qy<h-1&&bin[q+w]&&seen[q+w]!==stamp){seen[q+w]=stamp;stack.push(q+w);}}
  const cw=x2-x1+1, ch=y2-y1+1, c=g.paint;c.width=cw;c.height=ch;
  const pc=c.getContext('2d'), img=pc.createImageData(cw,ch), d=img.data;
  for(const q of list){const qx=q%w, i=(((q-qx)/w-y1)*cw+qx-x1)*4;d[i]=251;d[i+1]=191;d[i+2]=36;d[i+3]=190;}
  pc.putImageData(img,0,0);
  g.region={stamp,x1,y1,cw,ch};
  return g.region;
 }

 function cursor(){
  let c='crosshair';
  if(space||(down&&down.pan&&down.moved))c=down?'grabbing':'grab';
  else if(tool==='Brush'||tool==='Eraser')c=hover?'none':'crosshair';
  else if(pickTools.includes(tool))c=objectAt(hover)>=0?'pointer':(tool==='Select'?'default':'crosshair');
  canvas.style.cursor=c;
 }
 function request(){if(!frame)frame=requestAnimationFrame(draw);}
 function path(list,close){ctx.beginPath();ctx.moveTo(...list[0]);list.slice(1).forEach(p=>ctx.lineTo(...p));if(close)ctx.closePath();}
 function draw(){
  frame=0;if(dead)return;
  const s=fit*zoom, u=ratio()/s;
  ctx.setTransform(1,0,0,1,0,0);ctx.fillStyle='#201A29';ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.setTransform(s,0,0,s,panX,panY);
  const ready=image.complete&&image.naturalWidth;
  if(ready)ctx.drawImage(image,0,0,W,H);
  let g=null;
  if(tool==='Threshold'&&ready){g=grid();threshold(g);ctx.imageSmoothingEnabled=false;ctx.drawImage(g.tint,0,0,W,H);}
  ctx.globalAlpha=data.opacity;
  if(overlay.complete&&overlay.naturalWidth){ctx.imageSmoothingEnabled=false;ctx.drawImage(overlay,0,0,W,H);}
  ctx.globalAlpha=1;
  const activeSnap=snapCost&&tool==='SAM 3';
  if(activeSnap){
   const sc=getSnapCost();
   if(sc){ctx.imageSmoothingEnabled=false;ctx.drawImage(renderSnap(sc),sc.x,sc.y);}
  }else if(previewImage?.complete&&previewImage.naturalWidth&&!(tool==='Threshold'&&thCleared)){
   ctx.imageSmoothingEnabled=false;ctx.drawImage(previewImage,preview.x,preview.y);
  }
  const over=pickTools.includes(tool)&&!down?objectAt(hover):-1;
  if(g&&hover&&over<0&&!down&&!space&&!activeSnap){const r=regionAt(g,hover);
   if(r)ctx.drawImage(g.paint,r.x1*W/g.w,r.y1*H/g.h,r.cw*W/g.w,r.ch*H/g.h);}
  ctx.imageSmoothingEnabled=true;ctx.lineJoin='round';ctx.lineCap='round';
  data.shapes.forEach((shape,i)=>{
   if(shape.selected){ctx.strokeStyle='#1E1530';ctx.lineWidth=4.5*u;ctx.stroke(hits[i]);
    ctx.strokeStyle='#FFFFFF';ctx.lineWidth=2.5*u;ctx.stroke(hits[i]);}
   else{ctx.strokeStyle=shape.color;ctx.lineWidth=1.5*u;ctx.stroke(hits[i]);}
   if(i===over){ctx.strokeStyle='#FBBF24';ctx.lineWidth=2*u;ctx.stroke(hits[i]);}});
  if(data.color_pick){
   const {foreground,background}=data.color_pick;
   for(const [sample,color] of [[foreground,'#FBBF24'],[background,'#FFFFFF']]){
    if(!sample)continue;
    ctx.beginPath();ctx.arc(sample[0]+.5,sample[1]+.5,4*u,0,2*Math.PI);
    ctx.lineWidth=3*u;ctx.strokeStyle='#1E1530';ctx.stroke();
    ctx.lineWidth=1.5*u;ctx.strokeStyle=color;ctx.stroke();
   }
  }
  if(sam){
   if(sam.window){const [x1,y1,x2,y2]=sam.window;ctx.setLineDash([6*u,4*u]);
    ctx.lineWidth=3*u;ctx.strokeStyle='#1E1530';ctx.strokeRect(x1,y1,x2-x1,y2-y1);
    ctx.lineWidth=1.5*u;ctx.strokeStyle='#FFFFFF';ctx.strokeRect(x1,y1,x2-x1,y2-y1);ctx.setLineDash([]);}
   // Include points are teal with a plus; exclude points are red with a minus.
   for(const [x,y,label] of sam.points){const cx=x+.5, cy=y+.5, r=6*u;
    ctx.beginPath();ctx.arc(cx,cy,r,0,2*Math.PI);ctx.fillStyle=label?'#0D9488':'#DC2626';ctx.fill();
    ctx.lineWidth=2*u;ctx.strokeStyle='#FFFFFF';ctx.stroke();
    ctx.beginPath();ctx.arc(cx,cy,r+1.5*u,0,2*Math.PI);ctx.lineWidth=1.5*u;ctx.strokeStyle='#1E1530';ctx.stroke();
    ctx.beginPath();ctx.moveTo(cx-r*.5,cy);ctx.lineTo(cx+r*.5,cy);
    if(label){ctx.moveTo(cx,cy-r*.5);ctx.lineTo(cx,cy+r*.5);}
    ctx.lineWidth=1.8*u;ctx.strokeStyle='#FFFFFF';ctx.stroke();}
  }
  ctx.strokeStyle='#FBBF24';ctx.lineWidth=2*u;
  if(points.length&&tool==='Polygon'){
   path(hover?[...points,hover]:points,false);ctx.stroke();
   const closable=points.length>=3&&near(points[0]);
   points.forEach((p,i)=>{ctx.beginPath();ctx.arc(p[0],p[1],(i===0&&closable?6:3.5)*u,0,7);
    ctx.fillStyle=i===0?'#FBBF24':'#FFFFFF';ctx.fill();ctx.lineWidth=1.5*u;ctx.strokeStyle='#1E1530';ctx.stroke();});}
  else if(points.length>1&&['Rectangle','Smart box','Crop','Zoom region'].includes(tool)){
   const a=points[0],b=points[1];ctx.setLineDash(tool==='Rectangle'?[]:[6*u,4*u]);
   const expanded=tool==='Zoom region' && Math.max(...dragBox.sizes)>samSide;
   if(expanded)ctx.strokeStyle='#5EEAD4';
   ctx.strokeRect(a[0],a[1],b[0]-a[0],b[1]-a[1]);ctx.setLineDash([]);
   if(tool==='Zoom region'){
    const [zw,zh]=dragBox.sizes;
    const label=`${zw} × ${zh} px${expanded?' · expanded':Math.max(zw,zh)===samSide?' · SAM 3':''}`;
    const lx=Math.min(a[0],b[0]), ly=Math.min(a[1],b[1]);
    ctx.font=`600 ${12*u}px sans-serif`;
    const tw=ctx.measureText(label).width, pad=5*u, bh=18*u;
    const ty=ly-bh-4*u>=0?ly-bh-4*u:ly+4*u;
    ctx.fillStyle='#1E1530';ctx.fillRect(lx,ty,tw+pad*2,bh);
    ctx.fillStyle=ctx.strokeStyle;ctx.fillText(label,lx+pad,ty+13*u);}}
  else if(points.length&&(tool==='Brush'||tool==='Eraser')){
   ctx.globalAlpha=.55;ctx.strokeStyle=tool==='Brush'?data.color:'#EF4444';ctx.lineWidth=data.size;
   path(points.length>1?points:[points[0],points[0]],false);ctx.stroke();ctx.globalAlpha=1;}
  if(hover&&(tool==='Brush'||tool==='Eraser')&&!space){
   ctx.beginPath();ctx.arc(hover[0],hover[1],data.size/2,0,7);
   ctx.strokeStyle='#1E1530';ctx.lineWidth=3*u;ctx.stroke();
   ctx.strokeStyle=tool==='Eraser'?'#FCA5A5':'#FFFFFF';ctx.lineWidth=1.5*u;ctx.stroke();}
  cursor();
 }
 function near(p){return hover&&Math.hypot(p[0]-hover[0],p[1]-hover[1])*fit*zoom/ratio()<8;}
 function send(op,e){
  if(busy)return;
  const payload={id:crypto.randomUUID(),tool,view_key:data.image_key,revision:data.revision,points:op,size:data.size,add:!!(e&&e.shiftKey),cut:!!(e&&e.altKey)};
  if(tool==='Threshold')payload.cutoff=cutoff;
  if(tool==='Color picker')payload.scope=data.color_pick.scope;
  if(tool==='SAM 3'){payload.scope=sam?.scope;payload.exclude=!!(e&&(e.altKey||e.button===2));setBusy(true);}
  setTriggerValue('operation',payload);points=[];request();
 }
 // Enter, Backspace, and Esc act on the SAM 3 points kept in Python.
 function samAction(action){
  if(busy||!sam||!sam.points.length)return false;
  if(action==='undo'||action==='clear')setBusy(true);
  setTriggerValue('operation',{id:crypto.randomUUID(),tool,revision:data.revision,points:[],action,snap:snapVal,scope:sam.scope});return true;
 }
 // Enter and Esc act on the Color picker / Fine color preview kept in Python.
 function colorAction(action){
  if(!data.color_pick||!data.color_pick.preview)return false;
  setTriggerValue('operation',{id:crypto.randomUUID(),tool,view_key:data.image_key,revision:data.revision,
   points:[],action,scope:data.color_pick.scope});return true;
 }
 // Enter and Esc act on the Threshold preview kept in Python.
 function thresholdAction(action){
  if(!thPick||!thPick.preview||thCleared)return false;
  setTriggerValue('operation',{id:crypto.randomUUID(),tool,view_key:data.image_key,revision:data.revision,
   points:[],action,scope:thPick.scope});return true;
 }
 function finishPolygon(e){if(points.length>=3)send(points,e);}

 canvas.onpointerdown=e=>{
  if(!image.complete || !image.naturalWidth || !overlay.complete || !overlay.naturalWidth)return;
  canvas.focus({preventScroll:true});e.preventDefault();canvas.setPointerCapture(e.pointerId);
  const p=point(e);hover=p;
  down={x:e.clientX,y:e.clientY,lastX:e.clientX,lastY:e.clientY,p,moved:false,
   pan:e.button!==0||space||clickTools.includes(tool)};
  if(down.pan)return;
  if(tool==='Polygon'){if(points.length>=3&&near(points[0])){down=null;finishPolygon(e);}else{points.push(p);request();}return;}
  points=[p];request();
 };
 canvas.onpointermove=e=>{
  hover=point(e);
  if(down){
   if(Math.hypot(e.clientX-down.x,e.clientY-down.y)>4)down.moved=true;
   if(down.pan){if(down.moved){const k=ratio();panX+=(e.clientX-down.lastX)*k;panY+=(e.clientY-down.lastY)*k;
     down.lastX=e.clientX;down.lastY=e.clientY;remember();}}
   else if(tool==='Brush'||tool==='Eraser')points.push(hover);
   else if(tool==='Zoom region')zoomDrag();
   else if(tool!=='Polygon')points=[points[0],hover];
  }
  request();
 };
 canvas.onpointerup=e=>{
  if(!down)return;const d=down;down=null;clearHold();
  if(d.pan){
   const exclude=tool==='SAM 3'&&e.button===2;
   if(!d.moved&&(e.button===0||exclude)&&!space&&clickTools.includes(tool))send([d.p],e);
   request();return;}
  if(tool==='Polygon')return;
  if(tool==='Brush'||tool==='Eraser'){send(points.length>1?points:[d.p,d.p],e);return;}
  if(tool==='Smart box'&&data.zoom_active&&!d.moved){send([d.p],e);return;}
  if(!d.moved||points.length<2){points=[];request();return;}
  if(tool==='Zoom region'){
   setTriggerValue('operation',{id:crypto.randomUUID(),tool,view_key:data.image_key,revision:data.revision,
    points:[dragBox.anchor,dragBox.end],native:true,extended:!!d.extended});
   points=[];request();return;
  }
  send(points,e);
 };
 canvas.onpointercancel=()=>{clearHold();down=null;points=[];request();};
 canvas.onpointerleave=()=>{if(!down){hover=null;request();}};
 canvas.oncontextmenu=e=>e.preventDefault();
 canvas.ondblclick=e=>{if(tool==='Polygon'){points.pop();finishPolygon(e);}};
 function handleEscape(e){
  if(tool==='SAM 3'&&sam?.points?.length){e.preventDefault();samAction('clear');return;}
  if(tool==='Threshold'&&thPick&&!thCleared){e.preventDefault();thresholdAction('clear');return;}
  if(tool==='Color picker'&&data.color_pick?.preview){e.preventDefault();colorAction('clear');return;}
  if(points.length||down){e.preventDefault();clearHold();points=[];down=null;request();return;}
  if(data.zoom_active||tool==='Zoom region'){
   e.preventDefault();
   setTriggerValue('operation',{id:crypto.randomUUID(),tool:'History',action:'exit_zoom',revision:data.revision,view_key:data.image_key});
  }
 }
 canvas.onkeydown=e=>{
  if(e.key===' '){e.preventDefault();if(!space){space=true;request();}return;}
  if(e.key==='Escape'){if(!e.defaultPrevented)handleEscape(e);return;}
  if(tool==='SAM 3'&&sam?.points?.length&&['Enter','Backspace'].includes(e.key)){
   e.preventDefault();samAction({Enter:'new',Backspace:'undo'}[e.key]);return;}
  if(tool==='Threshold'&&thPick&&!thCleared&&e.key==='Enter'){
   e.preventDefault();thresholdAction(thPick.intent||'new');return;}
  if(tool==='Color picker'&&data.color_pick?.preview&&e.key==='Enter'){
   e.preventDefault();colorAction('save');return;}
  if(tool==='Polygon'&&e.key==='Enter'){e.preventDefault();finishPolygon(e);}
  if(tool==='Polygon'&&e.key==='Backspace'){e.preventDefault();points.pop();request();}
 };
 const onWinKey=e=>{
  if(e.key!=='Escape'||e.repeat)return;
  handleEscape(e);
 };
 window.addEventListener('keydown',onWinKey,true);
 canvas.onkeyup=e=>{if(e.key===' '){space=false;request();}};
 canvas.onblur=()=>{space=false;};
 canvas.onwheel=e=>{
  const mode=e.deltaMode, dx=e.deltaX, dy=e.deltaY;
  if(!dx&&!dy)return;
  e.preventDefault();
  if((e.metaKey||e.ctrlKey)&&dy){
   const p=point(e), old=zoom;
   zoom=Math.max(.5,Math.min(16,zoom*(dy<0?1.15:1/1.15)));
   panX-=p[0]*fit*(zoom-old);panY-=p[1]*fit*(zoom-old);
  }else{
   // Browsers may report Shift-wheel on either axis.
   const x=e.shiftKey?(dx||dy):dx, y=e.shiftKey?0:dy;
   const rect=canvas.getBoundingClientRect();
   const scaleX=mode===1?16:mode===2?rect.width:1;
   const scaleY=mode===1?16:mode===2?rect.height:1;
   const k=canvas.width/(rect.width||canvas.width);
   panX-=x*scaleX*k;panY-=y*scaleY*k;
  }
  hover=point(e);remember();request();
 };

 bar.hidden=tool!=='Threshold';
 const measureBtns=parentElement.querySelectorAll('[data-measure-btn]');
 const activeMeasure=green?'Greenness':'Brightness';
 measureBtns.forEach(b=>{
  const on=b.dataset.measureBtn===activeMeasure;
  b.classList.toggle('active',on);
  b.setAttribute('aria-pressed',on?'true':'false');
  b.onclick=()=>{
   if(b.dataset.measureBtn!==activeMeasure){
    setTriggerValue('operation',{id:crypto.randomUUID(),tool:'History',action:'measure',measure:b.dataset.measureBtn,revision:data.revision,view_key:data.image_key});
   }
  };
 });
 $('[data-presets]').hidden=green;$('[data-green-note]').hidden=!green;
 function setCutoff(v,trigger){cutoff=v;thCleared=true;if(tool==='Threshold')snapBar.hidden=true;
  range.value=String(v);value.textContent=String(v);request();
  if(trigger!==undefined)setTriggerValue('cutoff',trigger);}
 range.value=String(cutoff);value.textContent=String(cutoff);
 mode.textContent=TH.auto?`Automatic (Otsu ${TH.otsu})`:`Manual · Otsu suggests ${TH.otsu}`;
 auto.disabled=TH.auto;
 range.oninput=()=>{setCutoff(+range.value);mode.textContent='Manual';};
 range.onchange=()=>setTriggerValue('cutoff',+range.value);
 auto.onclick=()=>setCutoff(TH.otsu,'auto');
 parentElement.querySelectorAll('[data-preset]').forEach(b=>{b.onclick=()=>setCutoff(+b.dataset.preset,+b.dataset.preset);});

 const showSnap=tool==='SAM 3'&&!!snapCost;
 snapBar.hidden=!showSnap;
 function syncSnapUI(v){
  snapVal=v;snapRange.value=String(v);snapOut.textContent=String(v);
  snapReset.disabled=v===0;
  snapNote.textContent=v===0?'SAM 3 outline · drag right to expand into missed edges and tips':'Expanded to bordering edge pixels · Enter or Add object saves';
 }
 if(showSnap){
  syncSnapUI(snapVal);
  snapRange.oninput=()=>{syncSnapUI(+snapRange.value);request();};
  snapRange.onchange=()=>setTriggerValue('snap',+snapRange.value);
  snapReset.onclick=()=>{syncSnapUI(0);request();setTriggerValue('snap',0);};
  snapRange.onkeydown=e=>{
   if(tool==='SAM 3'&&['Enter','Backspace'].includes(e.key)){
    e.preventDefault();samAction({Enter:'new',Backspace:'undo'}[e.key]);
   }
  };
 }
 $('[data-hint]').textContent=data.hint;
 finish.hidden=tool!=='Polygon';
 finish.onclick=e=>finishPolygon(e);
 $('[data-cancel]').onclick=()=>{points=[];down=null;request();};
 $('[data-reset]').onclick=()=>{zoom=1;panX=panY=0;remember();request();};
 const undoBtn=$('[data-undo]'), redoBtn=$('[data-redo]'), zoomBtn=$('[data-zoom]');
 undoBtn.disabled=!data.can_undo;
 redoBtn.disabled=!data.can_redo;
 zoomBtn.disabled=!!data.zoom_disabled;
 zoomBtn.classList.toggle('active',!!data.zoom_selected);
 zoomBtn.setAttribute('aria-pressed',data.zoom_selected?'true':'false');
 undoBtn.onclick=()=>{if(data.can_undo)setTriggerValue('operation',{id:crypto.randomUUID(),tool:'History',action:'undo',revision:data.revision,view_key:data.image_key});};
 redoBtn.onclick=()=>{if(data.can_redo)setTriggerValue('operation',{id:crypto.randomUUID(),tool:'History',action:'redo',revision:data.revision,view_key:data.image_key});};
 zoomBtn.onclick=()=>{if(!data.zoom_disabled)setTriggerValue('operation',{id:crypto.randomUUID(),tool:'History',action:'zoom',revision:data.revision,view_key:data.image_key});};
 if(previewImage){previewImage.onload=request;previewImage.src=preview.url;}
 image.onerror=overlay.onerror=()=>{
  $('[data-hint]').textContent='The browser could not display this region. Return to the overview and choose a smaller area.';
 };
 image.onload=request;overlay.onload=request;overlay.src=data.overlay;request();
 return ()=>{clearHold();dead=true;if(frame)cancelAnimationFrame(frame);
  window.removeEventListener('keydown',onWinKey,true);
  canvas.onpointerdown=canvas.onpointermove=canvas.onpointerup=canvas.onwheel=canvas.onkeydown=canvas.onkeyup=null;
  range.oninput=range.onchange=auto.onclick=null;
  snapRange.oninput=snapRange.onchange=snapRange.onkeydown=snapReset.onclick=null;
  undoBtn.onclick=redoBtn.onclick=zoomBtn.onclick=null;
  measureBtns.forEach(b=>{b.onclick=null;});};
}
'''

CSS = '''
.stage{position:relative}
.stage.is-busy canvas{cursor:progress}
.busy{position:absolute;top:.75rem;right:.75rem;z-index:10;display:flex;align-items:center;gap:.5rem;
 padding:.45rem .8rem;border-radius:999px;background:rgba(43,29,63,.92);color:#FFFFFF;
 font-family:var(--st-font);font-size:.85rem;font-weight:600;box-shadow:0 4px 12px rgba(0,0,0,.22);pointer-events:none}
.busy[hidden]{display:none}
.spinner{width:15px;height:15px;border:2.5px solid rgba(255,255,255,.32);border-top-color:#5EEAD4;
 border-radius:50%;animation:rl-spin .75s linear infinite;flex-shrink:0}
@keyframes rl-spin{to{transform:rotate(360deg)}}
canvas{width:100%;height:auto;touch-action:none;border-radius:var(--st-base-radius);display:block;outline:none}
canvas:focus-visible{box-shadow:0 0 0 2px var(--st-primary-color)}
.threshold{border:1px solid var(--st-border-color);border-radius:var(--st-base-radius);padding:.6rem .9rem .2rem;
 margin-bottom:.6rem;background:var(--st-secondary-background-color);font-family:var(--st-font);color:var(--st-text-color)}
.threshold[hidden]{display:none}
.top{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap}
.top label{font-weight:700;font-size:1rem}
.top output{display:inline-block;min-width:2.2rem;font-weight:700;font-size:1.05rem;font-variant-numeric:tabular-nums;color:var(--st-primary-color)}
.segmented-sm button{padding:.22rem .65rem;font-size:.85rem}
.mode{font-size:.85rem;flex:1}
input[type=range]{width:100%;margin:.5rem 0 0;accent-color:var(--st-primary-color);cursor:pointer}
.presets{display:flex;align-items:center;gap:.4rem;font-size:.8rem;margin:.3rem 0 .5rem}
.presets button{padding:.05rem .55rem;font-size:.78rem}
.presets[hidden]{display:none}
.hint{color:var(--st-text-color);font-family:var(--st-font);font-size:.95rem;margin:.2rem 0 .5rem}
.keys{color:var(--st-text-color);font-family:var(--st-font);font-size:.8rem;opacity:.8;margin:.4rem 0}
.actions{display:flex;align-items:center;flex-wrap:wrap;gap:.5rem;margin-top:.5rem}
.segmented{display:inline-flex;align-items:stretch}
.segmented button{display:inline-flex;align-items:center;gap:.35rem;border-radius:0;margin-left:-1px;position:relative}
.segmented button:first-child{margin-left:0;border-radius:var(--st-button-radius) 0 0 var(--st-button-radius)}
.segmented button:last-child{border-radius:0 var(--st-button-radius) var(--st-button-radius) 0}
.segmented button:hover:not(:disabled),.segmented button:focus-visible{z-index:1}
.segmented button.active{background:var(--st-primary-color);border-color:var(--st-primary-color);color:#FFFFFF;font-weight:600;z-index:1}
.segmented button.active:hover:not(:disabled){filter:brightness(1.1);color:#FFFFFF}
.segmented svg{width:1rem;height:1rem;flex-shrink:0}
button{font-family:var(--st-font);font-size:.875rem;line-height:1.4;padding:.4rem .9rem;cursor:pointer;
 border-radius:var(--st-button-radius);border:1px solid var(--st-border-color);
 background:var(--st-background-color);color:var(--st-text-color)}
button:hover:not(:disabled){border-color:var(--st-primary-color);color:var(--st-primary-color)}
button:focus-visible{outline:2px solid var(--st-primary-color);outline-offset:2px}
button.primary{background:var(--st-primary-color);border-color:var(--st-primary-color);color:#FFFFFF;font-weight:600}
button.primary:hover{filter:brightness(1.1);color:#FFFFFF}
button:disabled{opacity:.45;cursor:not-allowed;filter:none}
button[hidden]{display:none}
'''

COMPONENT = st.components.v2.component('regionlab_canvas', html='''
<div>
<div class="threshold" data-threshold hidden>
 <div class="top">
  <div class="segmented segmented-sm" role="group" aria-label="Threshold measure">
   <button type="button" data-measure-btn="Brightness">Brightness</button>
   <button type="button" data-measure-btn="Greenness">Greenness</button>
  </div>
  <output data-value></output>
  <span class="mode" data-mode></span>
  <button type="button" data-auto>Auto (Otsu)</button>
 </div>
 <input id="rl-cutoff" type="range" min="0" max="255" step="1" data-range>
 <div class="presets" data-presets>Presets <button type="button" data-preset="100">low · 100</button>
  <button type="button" data-preset="125">medium · 125</button>
  <button type="button" data-preset="150">high · 150</button></div>
 <div class="presets" data-green-note hidden>127 is neutral: white, gray, black, and glare. Green leaves usually read
  above 135.</div>
</div>
<div class="threshold" data-sam-snap hidden>
 <div class="top"><label for="rl-snap">Snap to edge <output data-snap-value>0</output></label>
  <span class="mode" data-snap-note></span><button type="button" data-snap-reset>Reset (0)</button></div>
 <input id="rl-snap" type="range" min="0" max="100" step="1" data-snap-range>
</div>
<p class="hint" data-hint></p>
<div class="stage" data-stage>
 <canvas tabindex="0" aria-label="Image annotation canvas"></canvas>
 <div class="busy" data-busy hidden role="status" aria-live="polite">
  <span class="spinner" aria-hidden="true"></span><span>Running SAM 3…</span>
 </div>
</div>
<div class="actions">
 <button type="button" class="primary" data-finish>Finish polygon</button>
 <div class="segmented" role="group" aria-label="Canvas actions">
  <button type="button" data-cancel title="Cancel drawing (Esc)"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12"/></svg><span>Cancel</span></button>
  <button type="button" data-reset title="Fit image to view"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/></svg><span>Fit</span></button>
  <button type="button" data-zoom title="Zoom region"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3M11 8v6M8 11h6"/></svg><span>Zoom</span></button>
  <button type="button" data-undo title="Undo"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 14 4 9l5-5M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/></svg><span>Undo</span></button>
  <button type="button" data-redo title="Redo"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m15 14 5-5-5-5M20 9H9.5a5.5 5.5 0 0 0 0 11H13"/></svg><span>Redo</span></button>
 </div>
</div>
<p class="keys">Scroll to pan · Command/Ctrl + scroll vertically to zoom · Shift + scroll to pan horizontally ·
 hold Space and drag or right-drag to pan · Esc cancels or exits zoom · Shift adds to the selected object,
 Alt cuts from it</p></div>
''', css=CSS, js=JS)


def data_url(array):
    return 'data:image/png;base64,' + base64.b64encode(png(array)).decode()


def message_budget():
    # Leave room for the Streamlit element envelope, keys, and widget metadata.
    return int(st.get_option('server.maxMessageSize') * 1_000_000) - 16384


def payload_bytes(data):
    # Data URLs contain only ASCII with no JSON escapes. Count them without
    # constructing another copy of the two largest strings.
    metadata = {**data, 'image': '', 'overlay': ''}
    return len(data['image']) + len(data['overlay']) + len(json.dumps(metadata))


def show(image_url, overlay_url, *, width, height, image_id, image_key, tool, size, opacity, color, shapes,
         threshold, key, on_cutoff_change, on_snap_change=None, revision=None, sam_side=1008, native_size=None,
         color_pick=None, sam=None, threshold_pick=None, zoom_active=False, can_undo=False, can_redo=False,
         zoom_selected=False, zoom_disabled=False):
    side = 'greener' if threshold.get('channel') == 'excess_green' else ('darker' if threshold['darker'] else 'lighter')
    hint = HINTS[tool].format(side=side)
    data = {'image': image_url, 'overlay': overlay_url, 'image_id': image_id, 'image_key': image_key,
        'width': width, 'height': height, 'tool': tool, 'size': size, 'opacity': opacity, 'color': color,
        'revision': revision, 'shapes': shapes, 'threshold': threshold, 'hint': hint, 'sam_side': sam_side,
        'native_size': native_size or (width, height), 'color_pick': color_pick, 'sam': sam,
        'threshold_pick': threshold_pick, 'zoom_active': bool(zoom_active),
        'can_undo': bool(can_undo), 'can_redo': bool(can_redo),
        'zoom_selected': bool(zoom_selected), 'zoom_disabled': bool(zoom_disabled)}
    if payload_bytes(data) > message_budget():
        st.warning('This view and its overlays exceed the server display limit. Clear the preview or choose a smaller zoom region.')
        return None
    return COMPONENT(data=data, key=key, on_operation_change=lambda: None, on_cutoff_change=on_cutoff_change,
        on_snap_change=on_snap_change or (lambda: None))
