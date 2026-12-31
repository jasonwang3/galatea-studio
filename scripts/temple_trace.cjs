// Subpixel diagnostic on the visible, depth-tested samples. Never write to
// the color buffer. A connected lash tip is legitimate even inside the ROI.
const SKIN=1, TIP=2, STROKE=3, ANCHOR=4;

module.exports = function templeTrace(width, height, angle, eye) {
  const [axis, level, span, rise] = eye;
  const mask = new Uint8Array(width*height);
  const side = -Math.sign(angle);
  return {
    sample(index, name, x, y, z, green) {
      mask[index]=0; // A nearer triangle replaces the entire previous sample.
      const dx=x*side-axis, dy=(y-level)/rise;
      if (dx<=0 || dy<=-.75 || dy>=.30 || z<=.075 ||
          !/^(Face$|FaceRim|FaceSill|Eye_)/.test(name)) return;
      const temporal=name==='Face' && dx>.4*span && z<.2 && dy>-.60 && dy<.18;
      if (green<125) mask[index]=temporal ? TIP : z>.24 ? ANCHOR : STROKE;
      else if (temporal) mask[index]=SKIN;
    },
    finish() {
      let visible=0, ink=0, detached=0, largest=0, anchor=0;
      for(const value of mask) {
        if (value===TIP || value===SKIN) visible++;
        if (value===ANCHOR) anchor++;
      }
      const queue=[];
      for(let start=0; start<mask.length; start++) {
        if (mask[start]!==TIP) continue;
        queue.length=0;
        queue.push(start);
        mask[start]=0;
        let count=1, linked=false;
        for(let t=0;t<queue.length;t++) {
          const i=queue[t], x=i%width;
          for(let row=i-width;row<=i+width;row+=width) {
            for(let j=row-(x>0);j<=row+(x+1<width);j++) {
              if (mask[j]>=TIP) {
                linked ||= mask[j]===ANCHOR;
                count+=mask[j]===TIP;
                queue.push(j);
                mask[j]=0;
              }
            }
          }
        }
        ink+=count;
        if(!linked) {
          detached+=count;
          largest=Math.max(largest,count);
        }
      }
      // No inferred success or defect when the reference itself is occluded.
      const available=visible>0 && anchor>0;
      return {angle,visible,anchor,ink,detached:available?detached:null,largest:available?largest:null};
    }
  };
};
