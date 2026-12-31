// Yaw-dependent UV correction for the painted cornea and its eyelid margins.
// Both renderers use the same rest vertices, texture, calibration and falloff.
// Vertices, occlusion and the clay pass are independent of these coordinates.
const oblique = 40 * Math.PI / 180;
const cosine = Math.cos(oblique), sine = Math.sin(oblique);
function ease(t) {
  t = Math.max(0, Math.min(1, t));
  return t * t * (3 - 2 * t);
}

module.exports = function portraitUV(name, pos, uv, out, crown, size, angle, info) {
  if (!info || info.chartOnly || !uv || !/^(Face$|FaceRim|FaceSill|Eye_)/.test(name)) return false;
  const {center, eye, unit, irisScale = 1, lowerArc = 1} = info;
  const [offset, level, span, height] = eye;
  const yaw = Math.abs(angle);
  const blend = ease(yaw / 38) * ease((120 - yaw) / 26);
  const profile = ease((yaw - 40) / 48);
  // Follow the camera tangent across the cornea and adjacent skin, even
  // between the principal views. A fixed side axis doubles the glint.
  const front = Math.max(0, Math.cos(yaw * Math.PI / 180));
  const lateralView = Math.sqrt(1 - front * front);
  const irisRate = 1 / ((.323 + .44 * front) * irisScale);
  const curve = info.fringe;
  const calibrated = Array.isArray(curve) && curve.length===257 && curve.every(Number.isFinite);
  const temple = name === 'Face' && !calibrated && !info.profileChart
    ? info.temple?.[angle > 0 ? 0 : 1] : null;
  const optical = (info.profileChart || calibrated && info.revision === 3) && info.coreSpan && info.coreDepth;
  out.set(uv);
  if (!blend) return true;
  for (let i = 0, j = 0; i < pos.length; i += 3, j += 2) {
    const x = Math.abs(pos[i]) / size, z = pos[i+2] / size;
    const dy = (crown - pos[i+1]) / size - level;
    const strength = blend * ease((dy + (calibrated || info.profileChart ? .219 : .163)) / .062) * ease((.116 - dy) / .047)
      * (calibrated || info.profileChart ? ease((z - .116) / .06) : ease((z - .16) / .087)) * ease((x - .001) / .029);
    // At the temporal fade the rest atlas may still contain the lash tip.
    // Carry the visible eye's tangent into its measured clean strip, even
    // on vertices just beyond the depth support of the original projection.
    const extend = temple > offset && temple < .414 && pos[i]*angle < 0 &&
      x > offset && z > .055 && z < .247 && dy > -.69*height && dy < .26*height;
    if (!strength && !extend) continue;

    // Tangent planes in Sculta skull coordinates. Keep the far canthus
    // behind the orbital contour as the eye turns away.
    const far = pos[i] * angle > 0;
    const lateral = (x - offset) * cosine;
    const depth = (z - .407) * sine;
    let local = far ? Math.max(x - offset, (lateral + depth + .017) / .413)
                    : (lateral - depth - .011) / .88;
    if (optical && far) {
      // The far iris and the lid share the camera tangent. Ease into
      // the canthus constraint instead of a discontinuous max derivative.
      const obliqueX = (x-offset)*front+(z-.407)*lateralView;
      const ray = (obliqueX+.018)/(.40+.12*(front-cosine));
      const cap = x-offset;
      const mix = ease((yaw-13)/24)*ease((78-yaw)/25)*ease((dy+.105)/.046);
      local += mix*(.5*(ray+cap+Math.hypot(ray-cap,.012))-local);
    }
    local -= Math.max(0, local - .050) * .246;
    const recess = (.400 - z) * lateralView + (x - offset) * front;
    let side = recess * irisRate - Math.max(0, recess - (.024 + .046 * front) * irisScale) * (irisRate - .244)
      + Math.max(0, recess - .121 - .025 * front) * 1.07;
    // Orthographic distance from the limbus along the viewing tangent.
    // A depth-only coordinate folds near the silhouette at oblique yaw.
    const backAxis = optical
      ? (info.coreDepth-z)*lateralView+(x-offset)*front
      : info.coreDepth-z+(x-offset)*front*(1-profile);
    if (info.coreDepth && info.coreSpan) {
      // Optical centre follows the measured corneal cap. Map the coloured
      // core, exposed sclera and outer lid with distinct, monotone slopes.
      const width = info.coreSpan * irisScale;
      const back = backAxis;
      const dist = back - .62*width;
      const rim = .53*width;
      const band = .55*span;
      side = Math.min(dist,rim)*band/rim
        + Math.max(0,dist-rim)*.385 + Math.max(0,dist-rim-.078)*.91;
    }
    const turn = far ? 0 : profile;
    // Tangential distance from the rear iris limbus to the outer canthus.
    // No change in the pigment core. Interpolate a validated, monotone LUT.
    if (calibrated && info.revision === 2 && info.coreDepth && info.coreSpan) {
      // Contract the pigment towards its centre at the lower limbus, smoothly
      // remapping the adjacent sclera. Anchor the pupil and the lash margin.
      const lower = ease((dy/height-.18)/.33)*ease((.8-dy/height)/.22);
      side += lower * .12 * side * ease((.99-Math.abs(side/span))/.51);
    }
    if (calibrated && info.coreDepth && info.coreSpan) {
      const start = 1.15*info.coreSpan*irisScale;
      const extent = .194 - start;
      const back = backAxis-start;
      if (back>0 && extent>.055) {
        const q = Math.min(1,back/extent)*256, k = Math.min(255,Math.floor(q));
        const fraction = curve[k]+(q-k)*(curve[k+1]-curve[k]);
        side = .55*span + (.158-.55*span)*fraction + Math.max(0,back-extent)*.7;
      }
    }
    if (optical) {
      const floor = ease((dy/height-.125)/.39)*ease((.77-dy/height)/.23);
      side -= floor*.21*side*ease((1.07-Math.abs(side/span))/.54);
    }
    local += turn * (side - local);

    // Round the upper stroke while preserving the lower lid and gaze.
    const a = local / span;
    const arch = far ? -.026 : .008 - .022*a - .092*a*a;
    const roof = .129 * (1 - Math.min(1, Math.abs((recess - .034) / .088)) ** 2)
      - .074 + Math.min(.205, Math.max(0, -recess) * 5.2)
      + .086 * ease((recess + .011) / .032) * ease((.114 - recess) / .071);
    let targetY = dy + height * ease((-dy / height + .09) / .46) * (arch + turn * (roof - arch))
      - turn * lowerArc * ease(dy / height * 2) * (.016 + .032 * front)
        * ease((recess - .004) / .025) * ease((.143 - recess) / .089);
    if (info.coreSpan) {
      // The source already includes a complete lower arc. Preserve its
      // height as the visible horizontal pupil contracts.
      const arc = ease((recess-.031)/.038)*ease((.17-recess)/.084);
      const sideY = dy - .006*lowerArc*arc*ease(dy/height*2)
        + .004*ease(-dy/height*2)*arc;
      targetY += turn * (sideY - targetY);
    }
    if (calibrated || info.profileChart) {
      // Register brow on its own tangent plane, away from the iris squeeze.
      const brow = ease((-dy-.073)/.039);
      const horizontal = .158 + 1.01*(.324-z)-offset;
      local += turn*brow*(horizontal-local);
      targetY += turn*brow*(dy-targetY);
      // Keep the occluded, far-side eye on its own side of the bridge.
      if (far) local = Math.max(local,-offset+.004);
      // Continue across clean albedo past the lash, without folding back
      // into a second copy of the stroke at the temporal fade boundary.
      if (!far && z<.186 && x>.20) {
        const limit = .355-offset;
        local += turn*ease((.186-z)/.03)*Math.max(0,limit-local);
      }
    }
    const u = center[0] + Math.sign(pos[i]) * (offset + local) * unit[0];
    const v = center[1] + (level + targetY) * unit[1];
    out[j] += strength * (Math.min(1, Math.max(0, u)) - uv[j]);
    if (extend) {
      const sign = Math.sign(pos[i]);
      const rest = (uv[j]-center[0])*sign/unit[0];
      const reach = Math.min(temple, offset+local);
      const weight = blend * ease((x-offset)/(.50*span)) * ease((z-.055)/.055)
        * ease((dy/height+.69)/.20) * ease((.26-dy/height)/.18);
      const delta = (reach-rest)*weight - sign*(out[j]-uv[j])/unit[0];
      if (rest < reach && delta > 0) out[j] += sign*unit[0]*delta;
    }
    if ((calibrated || info.profileChart) && turn && z<.18 && z>.085 && x>.20) {
      const sign=Math.sign(pos[i]);
      const margin = (out[j]-center[0])*sign/unit[0];
      const keep = turn*ease((.18-z)/.028)*ease((z-.085)/.045)*ease((x-.2)/.05)
        *ease((.108-dy)/.052)*ease((dy+.19)/.05);
      out[j] += sign*unit[0]*keep*Math.max(0,.354-margin);
    }
    out[j+1] += strength * (Math.min(1, Math.max(0, v)) - uv[j+1]);
  }
  return true;
};

// Correct the iris on the visible fragment. Interpolating a non-linear
// pigment coordinate across a long lid triangle creates a false notch.
module.exports.limbus = function limbus(u, x, y, z, angle, info) {
  if (info?.revision!==3 || !info.coreSpan || !info.coreDepth ||
      x*angle>=0 || Math.abs(angle)<60 || y<.45 || y>.74) return u;
  const [offset,level,span,height]=info.eye;
  const yaw=Math.abs(angle), co=Math.max(0,Math.cos(yaw*Math.PI/180));
  const dy=(y-level)/height;
  const dist=((info.coreDepth-z)*Math.sqrt(1-co*co)+(Math.abs(x)-offset)*co)
              /(info.coreSpan*info.irisScale);
  const weight=ease((yaw-60)/19)*ease((111-yaw)/18)
       *ease((dy+.60)/.17)*ease((.76-dy)/.17)
       *ease((dist+.41)/.37)*(info.arcFit ? ease((4.05-dist)/.95) : ease((3.6-dist)/1.28));
  if (!weight) return u;
  const lower=ease((dy-.15)/.35);
  const t=(dist-.652)*1.055*(1-.25*lower);
  const bias = (info.axisShift||0)*Math.sign(x);
  const coord=offset+bias+span*(Math.min(t,.615)+(info.arcFit ? .032 : .125)*Math.max(t-.615,0));
  return u+weight*(info.center[0]+Math.sign(x)*coord*info.unit[0]-u);
};

// Match the vertical lower-lid arc as the horizontal map leaves the iris.
// The smooth window is zero before the limbus and the outer canthus.
module.exports.lowerLid = function lowerLid(v,x,y,z,angle,info) {
  if (!info?.arcFit || !info.coreSpan || !info.coreDepth || x*angle>=0 ||
      Math.abs(angle)<60 || y<.45 || y>.74) return v;
  const [offset,level,,height]=info.eye;
  const yaw=Math.abs(angle), co=Math.max(0,Math.cos(yaw*Math.PI/180));
  const dy=(y-level)/height;
  const dist=((info.coreDepth-z)*Math.sqrt(1-co*co)+(Math.abs(x)-offset)*co)
              /(info.coreSpan*info.irisScale);
  const w=ease((yaw-60)/19)*ease((111-yaw)/18)*ease((dy-.145)/.30)
       *ease((1.02-dy)/.29)*ease((dist-1)/.56)*ease((3.38-dist)/1.78);
  return v-info.unit[1]*height*.064*w;
};

// Project the registered profile albedo onto the visible orbital surface.
// The fragment's real tangent, not a flat screen rectangle, follows head yaw.
module.exports.profileSample=function(info,x,y,z,angle){
  const chart=info?.profileChart, yaw=Math.abs(angle);
  const chartY=y-(info?.chartLift || 0);
  if(chart && info.lipChart && y>.812 && y<.899 && z>.305 && yaw>58 && yaw<112){
    const [cx,top,sx,sy]=chart;
    const [du,dv]=info.lipChart;
    const alpha=ease((yaw-58)/23)*ease((112-yaw)/15)*ease((y-.812)/.018)
                *ease((.899-y)/.018)*ease((z-.305)/.048);
    return [cx+sx*(z+du),top+sy*(y+dv),alpha];
  }
  const upper=info?.chartOnly ? .32 : .49;
  if(!chart || x*angle>=0 || yaw<=56 || yaw>=114 || chartY<upper || chartY>.71 || z<.105)return null;
  const [cx,top,sx,sy,start,end]=chart;
  const co=Math.cos(yaw*Math.PI/180);
  const u=z*Math.sin(yaw*Math.PI/180)+(info.eye[0]-Math.abs(x))*co;
  const limit=info.chartOnly ? .65+.05*ease((u-.246)/.102) : .71;
  const a=ease((yaw-56)/24)*ease((114-yaw)/18)*ease((chartY-upper)/.032)*ease((limit-chartY)/.036)
          *ease((u-start+.021)/.034)*ease((end+.025-u)/.034)*ease((Math.abs(x)-.009)/.041);
  return a ? [cx+sx*u,top+sy*y,a] : null;
};

// Local cel terminator on the resting jaw. Return (light, influence) for
// interpolation on the real mesh. No changes to normals, AO or the clay pass.
module.exports.jawLight = function(pos, crown, size, angle, jaw, out) {
  out.fill(0);
  const yaw=Math.abs(angle);
  if (!jaw || yaw<=12 || yaw>=110) return;
  const blend=ease((yaw-40)/50);
  const turn=ease((yaw-12)/28)*ease((110-yaw)/20);
  const co=Math.cos(yaw*Math.PI/180)*Math.sign(angle), si=Math.sin(yaw*Math.PI/180);
  const [a,b,c]=jaw[0].map((n,i)=>n+(jaw[1][i]-n)*blend);
  for(let i=0,j=0;i<pos.length;i+=3,j+=2){
    const y=(crown-pos[i+1])/size;
    if(y<.75 || y>1.05) continue;
    const z=pos[i+2]/size;
    const u=co*pos[i]/size+si*z;
    const edge=(a*u+b)*u+c-(.0015+.003*(1-blend)*ease((u-.05)/.08));
    // Fade onto the original key behind the lobe, never paint the back of the head.
    const weight=turn*ease((u+.13-.12*blend)/.10)*ease((z+.055)/.13)
                     *ease((y-.75)/.07)*ease((1.05-y)/.04);
    out[j]=ease((edge+.006-y)/.012);
    out[j+1]=weight;
  }
};

// Map both charts through one iris centre and limbus during a turn. The
// projected sclera extends farther laterally than the foreshortened iris.
// Compute the same offsets on rest vertices for WebGL and the review raster.
module.exports.match=function match(pos,rest,uv,shift,crown,size,angle,info){
  shift.fill(0);
  uv.set(rest);
  const {rect,front,profile}=info.correspondence;
  const [cx,top,w,h]=rect;
  const [,,sw,sh]=info.profileChart;
  const yaw=Math.abs(angle);
  const weight=ease((yaw-56)/24)*ease((114-yaw)/18);
  if(!weight || weight===1)return;
  const theta=yaw*Math.PI/180, co=Math.cos(theta),si=Math.sin(theta);
  const toward=angle<0?1:-1;
  const [axis,level,span]=front[angle<0?1:0];
  const [side,mid,core]=profile;
  const dx=info.centerOffset;
  const transfer=(d,a,b)=>{
    const rimA=.5*a,rimB=.5*b;
    if(d<rimA)return d*b/a;
    const midA=a>b ? .09 : .103,midB=b>a ? .09 : .103;
    return d<=midA ? rimB+(d-rimA)*(midB-rimB)/(midA-rimA) : midB+(d-midA)*(a>b?1.1:1/1.1);
  };
  for(let i=0,j=0;i<pos.length;i+=3,j+=2){
    const x=pos[i]/size,y=(crown-pos[i+1])/size-info.chartLift,z=pos[i+2]/size;
    if(x*toward<.02 || z<.105 || y<.315 || y>.72)continue;
    const u=(rest[j]-cx)/w, v=(rest[j+1]-top)/h;
    const a=(u-axis)*toward;
    const b=side+dx-(z*si+(info.eye[0]-Math.abs(x))*co);
    const support=4*weight*(1-weight)*ease((y-.315)/.076)*ease((.72-y)/.055)
      *ease((.24-Math.abs(a))/.064)*ease((.246-Math.abs(b))/.062)
      *ease((x*toward-.02)/.04);
    // Brows span the orbital arch. Their medial reach does not contract
    // by the same ratio as a pigment disc on a convex cornea.
    const brow=1-ease((y-.452)/.052);
    const fromSide=transfer(b,core,span), toSide=transfer(a,span,core);
    const browFront=b<0 ? b*1.65 : b*.86;
    const browSide=a<0 ? a/1.65 : a/.86;
    const du=Math.max(-.074,Math.min(.074,fromSide+(browFront-fromSide)*brow-a));
    const ds=Math.max(-.074,Math.min(.074,toSide+(browSide-toSide)*brow-b));
    const dv=Math.max(-.043,Math.min(.043,(y-mid)-(v-level)+.004*brow));
    uv[j]+=w*toward*du*support*weight;
    uv[j+1]+=h*dv*support*weight;
    shift[j]=-sw*ds*support*(1-weight);
    shift[j+1]=-sh*dv*support*(1-weight);
  }
};
