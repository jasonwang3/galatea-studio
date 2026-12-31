import * as THREE from "three";
import portraitLook from "./portrait_look.cjs";
import portraitUV from "./portrait_uv.cjs";

// A welded skin is one indexed primitive. Frame semantic regions without
// splitting the mesh or introducing new seams along a camera boundary.
export function regionBounds(scene,name) {
  const skin=scene.getObjectByName("Face");
  const regions=skin?.userData.regions;
  if(regions?.[name]){
    const position=skin.geometry.getAttribute("position");
    const bounds=new THREE.Box3(), v=new THREE.Vector3();
    let offset=0;
    for(const [label,count] of Object.entries(regions)){
      if(label===name){
        for(let i=offset;i<offset+count;i++)bounds.expandByPoint(v.fromBufferAttribute(position,i));
        return bounds.applyMatrix4(skin.matrixWorld);
      }
      offset+=count;
    }
  }
  const object=scene.getObjectByName(name);
  return object ? new THREE.Box3().setFromObject(object) : null;
}

// Analytic cel lighting uses the same camera-space key as review_render.cjs.
// Draw the silhouette just behind the real surface, using the same joints.
export function stylePortrait(gltf, scene) {
  const look=portraitLook(gltf.parser.json.extras);
  if(!look) return;
  gltf.scene.updateMatrixWorld(true);
  const bounds=regionBounds(gltf.scene,"Face");
  const lines = new THREE.Group();
  const tint = gltf.parser.json.extras.portraitInk;
  const color = tint ? (tint[0]<<16)+(tint[1]<<8)+tint[2] : 0x6f2f37;
  const ink = new THREE.MeshBasicMaterial({color,side:THREE.BackSide});
  ink.onBeforeCompile = shader => {
    shader.uniforms.inkWidth={value:look.width};
    const continuous=!!gltf.scene.getObjectByName("Face").userData.regions?.Face;
    shader.uniforms.inkHead={value:new THREE.Vector2(bounds.max.y,bounds.max.y-bounds.min.y)};
    shader.vertexShader = "uniform float inkWidth; uniform vec2 inkHead;\n#define USE_OUTLINE_NORMAL\n" + shader.vertexShader
      .replace("#if defined ( USE_ENVMAP ) || defined ( USE_SKINNING )", "#if defined ( USE_OUTLINE_NORMAL ) || defined ( USE_ENVMAP ) || defined ( USE_SKINNING )")
      .replace("#include <project_vertex>", `
        // No hull expansion into the orbital opening. Keep the exterior
        // skull silhouette and the authored eyelashes intact.
        vec3 rest=(position-vec3(0.,inkHead.x,0.))/inkHead.y;
        float socket=(1.-smoothstep(.29,.363,abs(rest.x)))*
          (1.-smoothstep(.11,.155,abs(rest.y+.628)))*smoothstep(.11,.21,rest.z);
        transformed += normalize(objectNormal)*${tint?"(inkWidth*inkHead.y*(1.-smoothstep(1.08,1.2,-rest.y)))":"0.00078"}*${continuous?"(1.-socket)":"1."};
        #include <project_vertex>
      `);
  };
  const done = new Set();
  const oralFit = gltf.parser.json.extras.oralProjection===2;
  const smileSpan = Number(gltf.parser.json.extras.smileSpan) || 0;
  const calibration = gltf.parser.json.extras.portraitUV;
  const viewAngle={value:0};
  const surfaces = [];
  const size = bounds.max.y - bounds.min.y;
  let previousYaw;
  gltf.scene.traverse(mesh=>{
    if(!mesh.isMesh)return;
    const neck=(mesh.name==="Torso" || mesh.userData.regions?.Face) && !!gltf.parser.json.extras.neckSkin;
    if (neck) mesh.material=mesh.material.clone();
    if (!neck && !/^(Face|Eye_|Ear_)/.test(mesh.name)) return;
    if (look.width && (mesh.name==="Face" || mesh.name.startsWith("Ear_"))) {
      // Keep these copies outside the simulation tree. Geometry is shared.
      const edge = mesh.clone(false);
      edge.material = ink;
      edge.frustumCulled = false;
      edge.matrixAutoUpdate = false;
      edge.matrix.copy(mesh.matrixWorld);
      edge.name = "Outline_"+mesh.name;
      lines.add(edge);
    }
    // Ear ink follows baked visibility, even when the head turns. Porcelain
    // is shared by face and ears, so keep a second instance for the pinnae.
    const ear=mesh.name.startsWith("Ear_");
    const mapped=calibration?.profileChart && /^(Face$|FaceRim|FaceSill|Eye_)/.test(mesh.name);
    if (ear || mapped) mesh.material = mesh.material.clone();
    const {position, uv} = mesh.geometry.attributes;
    const jaw=neck && uv && calibration?.jaw && mesh.userData.regions?.Face
      ? new THREE.BufferAttribute(new Float32Array(2*position.count),2) : null;
    if(jaw) mesh.geometry.setAttribute("jawLight",jaw);
    const shift=mapped && uv && calibration.correspondence
      ? new THREE.BufferAttribute(new Float32Array(2*position.count),2) : null;
    if(shift) mesh.geometry.setAttribute("chartShift",shift);
    if (calibration && uv && !ear) surfaces.push({name:mesh.name, pos:position.array, uv, rest:uv.array.slice(), jaw,shift});
    const surface = mesh.material;
    if (done.has(surface)) return;
    done.add(surface);
    const optical = calibration?.revision===3 && calibration.coreSpan>0 && calibration.coreDepth>0 && !!uv && !ear;
    surface.customProgramCacheKey=()=>(neck?"galatea-neck-v1":ear?"galatea-ear-v11":"galatea-portrait-v11")+smileSpan+oralFit+optical+!!calibration?.arcFit+!!mapped+!!jaw+!!calibration?.lipChart+look.legacy+!!shift;
    surface.onBeforeCompile=shader=>{
      // Anchor the two-tone light to the resting skull. The second term
      // rotates with the camera while the ink follows the skinned surface.
      shader.uniforms.shadowLoss={value:new THREE.Vector3(...look.shadow)};
      shader.uniforms.portraitBounds={value:new THREE.Vector2(bounds.max.y,bounds.max.y-bounds.min.y)};
      const varying = "uniform vec2 portraitBounds; varying vec4 portraitPoint; varying float portraitRamp;\n";
      shader.vertexShader=(jaw?"attribute vec2 jawLight;\n":"")+varying+shader.vertexShader.replace("#include <begin_vertex>", `
        #include <begin_vertex>
        portraitPoint=vec4(position.x, portraitBounds.x-position.y, position.z, 0.0)/portraitBounds.y;
        portraitPoint.w=clamp(-modelViewMatrix[0][2],-1.0,1.0);
        vec3 skull = position - vec3(0.0,${look.legacy?"1.555":"portraitBounds.x-.61*portraitBounds.y"},0.0);
        float lightDepth = (modelViewMatrix * vec4(skull,0.0)).z;
        float key = .40*skull.z+.64*skull.y+.32*lightDepth;
        portraitRamp = clamp(${look.legacy?"(key+.016)/.003":"(key/portraitBounds.y-.034)/.044"},0.0,1.0);
        ${jaw?"portraitRamp=mix(portraitRamp,jawLight.x,jawLight.y);":""}
      `);
      if (optical) {
        const [offset,level,span,height]=calibration.eye;
        shader.uniforms.viewAngle=viewAngle;
        shader.uniforms.irisAxis={value:new THREE.Vector4(offset,level,span,height)};
        shader.uniforms.irisFit={value:new THREE.Vector4(calibration.coreDepth,calibration.coreSpan*calibration.irisScale,calibration.axisShift||0,calibration.unit[0])};
        shader.uniforms.irisCentre={value:calibration.center[0]};
        const sample=THREE.ShaderChunk.map_fragment.replace(/\bvMapUv\b/g,"irisUv");
        shader.fragmentShader="uniform float viewAngle,irisCentre; uniform vec4 irisAxis,irisFit;\n"+shader.fragmentShader.replace("#include <map_fragment>",`
          #ifdef USE_MAP
          vec2 irisUv=vMapUv;
          float yaw=abs(viewAngle);
          vec3 p=portraitPoint.xyz;
          if (p.x*viewAngle<0. && yaw>=60. && p.y>=.45 && p.y<=.74) {
            float co=max(0.,cos(radians(yaw)));
            float dy=(p.y-irisAxis.y)/irisAxis.w;
            float dist=((irisFit.x-p.z)*sqrt(max(0.,1.-co*co))+(abs(p.x)-irisAxis.x)*co)/irisFit.y;
            float w=smoothstep(60.,79.,yaw)*(1.-smoothstep(93.,111.,yaw))
                   *smoothstep(-.60,-.43,dy)*(1.-smoothstep(.59,.76,dy))
                   *smoothstep(-.41,-.04,dist)*(1.-smoothstep(${calibration.arcFit?"3.10,4.05":"2.32,3.6"},dist));
            float t=(dist-.652)*1.055*(1.-.25*smoothstep(.15,.5,dy));
            float coord=irisAxis.x+irisFit.z*sign(p.x)+irisAxis.z*(min(t,.615)+${calibration.arcFit?".032":".125"}*max(t-.615,0.));
            if (${calibration.arcFit?"true":"false"}) {
              float k=smoothstep(60.,79.,yaw)*(1.-smoothstep(93.,111.,yaw))
                     *smoothstep(.145,.445,dy)*(1.-smoothstep(.73,1.02,dy))
                     *smoothstep(1.,1.56,dist)*(1.-smoothstep(1.60,3.38,dist));
              irisUv.y-=${Number(calibration.unit[1]).toFixed(9)}*irisAxis.w*.064*k;
            }
            irisUv.x=mix(irisUv.x,irisCentre+sign(p.x)*coord*irisFit.w,w);
          }
          #endif
          ${sample}
        `);
      }
      if (mapped) {
        if(shift){
          shader.vertexShader="attribute vec2 chartShift; varying vec2 alignedUV;\n"+
            shader.vertexShader.replace("#include <begin_vertex>","#include <begin_vertex>\n alignedUV=chartShift;");
          shader.fragmentShader="varying vec2 alignedUV;\n"+shader.fragmentShader;
        }
        const [cx,cy,sx,sy,start,end]=calibration.profileChart;
        shader.uniforms.chartRect={value:new THREE.Vector4(cx,cy,sx,sy)};
        shader.uniforms.chartLimits={value:new THREE.Vector3(start,end,calibration.eye[0])};
        shader.uniforms.chartYaw=viewAngle;
        shader.uniforms.chartLift={value:calibration.chartLift||0};
        shader.uniforms.chartTop={value:calibration.chartOnly ? .32 : .49};
        const lip=calibration.lipChart;
        if(lip) shader.uniforms.lipShift={value:new THREE.Vector2(...lip)};
        const join=`
          vec3 qChart=portraitPoint.xyz;
          float yawChart=abs(chartYaw);
          if(qChart.x*chartYaw<0. && yawChart>56. && yawChart<114. && qChart.z>=.105) {
            float theta=radians(yawChart);
            float uChart=qChart.z*sin(theta)+(chartLimits.z-abs(qChart.x))*cos(theta);
            float chartY=qChart.y-chartLift;
            float chartEnd=chartTop<.4 ? .65+.05*smoothstep(.246,.348,uChart) : .71;
            float aChart=smoothstep(56.,80.,yawChart)*(1.-smoothstep(96.,114.,yawChart))
              *smoothstep(chartTop,chartTop+.032,chartY)*(1.-smoothstep(chartEnd-.036,chartEnd,chartY))
              *smoothstep(-.021,.013,uChart-chartLimits.x)*(1.-smoothstep(-.009,.025,uChart-chartLimits.y))
              *smoothstep(.009,.05,abs(qChart.x));
            vec4 sideColor=texture2D(map,chartRect.xy+vec2(uChart,qChart.y)*chartRect.zw${shift?"+alignedUV":""});
            sampledDiffuseColor=mix(sampledDiffuseColor,sideColor,aChart);
          }
          ${lip?`
          if(qChart.y>.812 && qChart.y<.899 && qChart.z>.305 && yawChart>58. && yawChart<112.){
            float fade=smoothstep(58.,81.,yawChart)*(1.-smoothstep(97.,112.,yawChart))
               *smoothstep(.812,.830,qChart.y)*(1.-smoothstep(.881,.899,qChart.y))
               *smoothstep(.305,.353,qChart.z);
            vec2 labial=chartRect.xy+(qChart.zy+lipShift)*chartRect.zw;
            sampledDiffuseColor=mix(sampledDiffuseColor,texture2D(map,labial),fade);
          }`:""}
          diffuseColor *= sampledDiffuseColor;`;
        shader.fragmentShader="uniform vec2 lipShift; uniform vec4 chartRect; uniform vec3 chartLimits; uniform float chartTop; uniform float chartLift; uniform float chartYaw;\n"+
          shader.fragmentShader.replace("#include <map_fragment>",THREE.ShaderChunk.map_fragment)
            .replace("diffuseColor *= sampledDiffuseColor;",join);
      }
      const earInk=ear?`
        float occlusion = pow(max(0.0,vColor.g),1.0/2.2);
        float fold = clamp((.90-occlusion)/.008,0.0,1.0);
        float rim = max(0.0,1.0-abs(.896-occlusion)*140.0);
        tint *= 1.0-fold*vec3(.035,.072,.015)-rim*vec3(.35,.56,.47);
      `:"";
      shader.fragmentShader="uniform vec3 shadowLoss;\n"+varying+shader.fragmentShader.replace("#include <opaque_fragment>", `
        vec3 tint = vec3(1.0)-(1.0-portraitRamp)*shadowLoss;
        ${earInk}
        outgoingLight = mix(outgoingLight, diffuseColor.rgb*pow(tint,vec3(2.2)),
          ${neck?"clamp((1.0-portraitPoint.y)*5.0+1.15,0.0,1.0)":"1.0"});
        float fx=portraitPoint.x, fy=portraitPoint.y, turn=portraitPoint.w;
        float span=${smileSpan.toFixed(6)};
        if (abs(turn)>.15 && abs(fx)<(span>0. ? .15 : .098) && fy>.68 && fy<.90 && portraitPoint.z>.35) {
          float t=span>0. ? (fy-.737)/.052 : (fy-.75)/.032;
          float line=.013*(1.-t*t)-.014;
          float nasal=max(0.,1.-abs(fx*sign(turn)-line)/.0045)*max(0.,1.-t*t);
          float smile=max(0.,1.-abs(fy-.848+.009*pow(abs(fx)/.064,2.))/.005)*max(0.,1.-pow(abs(fx)/.073,4.));
          float ala=0.;
          if(span>0.) {
            float a=abs(fx)/(span*(${oralFit ? ".44" : ".54"}+.27*pow(abs(turn),6.)));
            smile=max(0.,1.-abs(fy-.85+.010*a*a)/.005)*max(0.,1.-pow(a,6.));
            vec2 offset=vec2((abs(fx)-.044)/.021,(fy-.785)/.006);
            ala=.55*max(0.,1.-dot(offset,offset))*abs(turn);
            if (${oralFit ? "true" : "false"}) {
              ala*=smoothstep(.84,.995,abs(turn));
              smile*=smoothstep(0.,.039,abs(fx))*pow(abs(turn),3.);
            }
          }
          ${mapped && calibration.lipChart?`if(fy>.812) smile*=1.-smoothstep(58.,81.,abs(chartYaw))*(1.-smoothstep(97.,112.,abs(chartYaw)))
            *smoothstep(.812,.830,fy)*(1.-smoothstep(.881,.899,fy))*smoothstep(.305,.353,portraitPoint.z);`:""}
          float brush=min(.82,ala+nasal*sin(abs(turn)*3.14159)*.95+smile*turn*turn);
          vec3 base=pow(max(outgoingLight,vec3(0.)),vec3(1./2.2));
          outgoingLight=pow(mix(base,vec3(113.,38.,56.)/255.,brush),vec3(2.2));
        }
        #include <opaque_fragment>
      `);
    };
  });
  scene.add(lines);
  return {
    project(yaw){
      if (yaw === previousYaw) return;
      previousYaw = yaw;
      viewAngle.value=yaw;
      for (const {name, pos, uv, rest, jaw, shift} of surfaces) {
        if(jaw){
          portraitUV.jawLight(pos,bounds.max.y,size,yaw,calibration.jaw,jaw.array);
          jaw.needsUpdate=true;
        }
        if(shift){
          portraitUV.match(pos,rest,uv.array,shift.array,bounds.max.y,size,yaw,calibration);
          uv.needsUpdate=shift.needsUpdate=true;
        }else if (portraitUV(name,pos,rest,uv.array,bounds.max.y,size,yaw,calibration)) uv.needsUpdate=true;
      }
    },
    finish(clay){lines.visible=!clay;},
    dispose(){scene.remove(lines);ink.dispose();}
  };
}
