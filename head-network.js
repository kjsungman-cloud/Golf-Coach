// SwingTrace / YOLO11m (AGPL-3.0). Rehydrate numeric weights only; never execute checkpoint code.
const clubDetector = (() => {
  const runtime = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
  const checkpoint = 'https://raw.githubusercontent.com/nishsm/golf-club-detection-swingtrace/609af10e19bae6741e016c41caa966c6e6124faf/weights/best.pt';
  let sessionPromise;
  async function fetchOK(url) {
    const r = await fetch(url);
    if (!r.ok) throw Error('모델 다운로드 오류 '+r.status);
    return r;
  }
  async function load() {
    if (!window.ort) await new Promise((ok,fail)=>{
      const tag=document.createElement('script');
      tag.src=runtime+'ort.wasm.min.js';tag.onload=ok;
      tag.onerror=()=>fail(Error('추론 엔진 다운로드 실패'));document.head.append(tag);
    });
    ort.env.wasm.numThreads=1;
    ort.env.wasm.wasmPaths=runtime;
    const [spec,data]=await Promise.all([fetchOK('head-model.json').then(r=>r.json()),fetchOK(checkpoint).then(r=>r.arrayBuffer())]);
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),n=>n.toString(16).padStart(2,'0')).join('');
    if(hash!==spec.hash)throw Error('모델 체크섬 오류');
    const table=new Float32Array(65536);
    for(let i=0;i<table.length;i++){
      const e=(i>>10)&31,m=i&1023,sign=i&32768?-1:1;
      table[i]=sign*(e===0?m*2**-24:e===31?(m?NaN:Infinity):(1+m/1024)*2**(e-15));
    }
    const packed=new DataView(data),weights=new Float32Array(spec.bytes/4);
    let dest=0;
    for(const [offset,count] of spec.spans)
      for(let j=0;j<count;j++)weights[dest++]=table[packed.getUint16(offset+j*2,true)];
    const zipped=Uint8Array.from(atob(spec.graph),ch=>ch.charCodeAt(0));
    const graph=await new Response(new Blob([zipped]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    return ort.InferenceSession.create(graph,{executionProviders:['wasm'],externalData:[{path:'weights.bin',data:new Uint8Array(weights.buffer)}]});
  }
  const w=640,h=384,area=w*h,canvas=document.createElement('canvas');
  canvas.width=w;canvas.height=h;const ctx=canvas.getContext('2d',{willReadFrequently:true});
  async function detect(v) {
    const session=await sessionPromise,scale=Math.min(w/v.videoWidth,h/v.videoHeight);
    const dw=Math.round(v.videoWidth*scale),dh=Math.round(v.videoHeight*scale);
    const left=Math.floor((w-dw)/2),top=Math.floor((h-dh)/2);
    ctx.fillStyle='#727272';ctx.fillRect(0,0,w,h);ctx.drawImage(v,left,top,dw,dh);
    const rgb=ctx.getImageData(0,0,w,h).data,planes=new Float32Array(3*area);
    for(let i=0;i<area;i++)for(let k=0;k<3;k++)planes[k*area+i]=rgb[4*i+k]/255;
    const tensor=new ort.Tensor('float32',planes,[1,3,h,w]);let result;
    try{
      result=await session.run({image:tensor});const a=result.pred.data,n=result.pred.dims[2];
      return [0,1,2].map(cls=>{
        let conf=.14,id=-1;
        for(let i=0;i<n;i++)if(a[(4+cls)*n+i]>conf){conf=a[(4+cls)*n+i];id=i}
        return id<0?null:{x:(a[id]-left)/scale,y:(a[n+id]-top)/scale,w:a[2*n+id]/scale,h:a[3*n+id]/scale,conf};
      });
    }finally{tensor.dispose();if(result)Object.values(result).forEach(t=>t.dispose())}
  }
  return {async prepare(){sessionPromise ||= load().catch(e=>{sessionPromise=null;throw e});await sessionPromise},detect};
})();
