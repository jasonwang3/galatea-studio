// Repeat in rest coordinates so the knit follows the material, including
// during scrub and export. 48 mm swatch with a fine chevron stitch.
export const size=256;
export function pattern(rest){
  const uv=new Float32Array(rest.count*2);
  // Mirror the two panels at the centre lines. A planar projection would
  // stretch stitches at the side and reverse their direction mid-panel.
  let width=0,near=Infinity,far=-Infinity;
  for(let i=0;i<rest.count;i++){
    width=Math.max(width,Math.abs(rest.getX(i)));
    near=Math.min(near,rest.getZ(i));far=Math.max(far,rest.getZ(i));
  }
  const radius=(width+(far-near)/2)/2;
  for(let i=0;i<rest.count;i++){
    const theta=Math.atan2(Math.abs(rest.getX(i))/width,(2*rest.getZ(i)-near-far)/(far-near));
    uv[2*i]=theta*radius/.048;
    uv[2*i+1]=-rest.getY(i)/.048;
  }
  return uv;
}

export function swatch(strength){
  const color=new Uint8Array(4*size*size),normal=new Uint8Array(color.length);
  const height=new Float64Array(size*size);
  const tau=2*Math.PI;
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const u=x/size,v=y/size;
    const stitch=Math.cos(tau*16*v+2.8*Math.cos(tau*16*u));
    const yarn=Math.sin(tau*32*u+.48*stitch);
    height[y*size+x]=.43*yarn+.36*stitch+.21*Math.cos(tau*(4*u+v));
  }
  for(let i=0;i<height.length;i++){
    const x=i%size,y=i-x;
    const dx=strength*.53*(height[y+(x+1)%size]-height[y+(x+size-1)%size]);
    const dy=strength*.53*(height[(i+size)%height.length]-height[(i+height.length-size)%height.length]);
    const z=1/Math.hypot(dx,dy,1);
    normal.set([128-127*dx*z,128+127*dy*z,127+128*z,255],4*i);
    const shade=255-strength*(28-24*height[i]);
    color.set([shade,shade,shade,255],4*i);
  }
  return {normal,color,roughness:.86};
}

export function checkKnit({normal,color,roughness}){
  let slope=0,sum=0,square=0;
  const n=normal.length/4;
  for(let i=0;i<normal.length;i+=4){
    slope+=((normal[i]-128)**2+(normal[i+1]-128)**2)/127**2;
    sum+=color[i];square+=color[i]**2;
  }
  const rms=Math.sqrt(slope/n),contrast=Math.sqrt(square/n-(sum/n)**2)/255;
  const weak=rms<.12||contrast<.025||roughness<.65;
  const excess=rms>.36||contrast>.085||roughness>1;
  return {rms,contrast,roughness,pass:!weak&&!excess,issue:weak?"weak":excess?"excess":null};
}
