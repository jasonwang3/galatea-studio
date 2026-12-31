// Interpret exported surface evidence identically in software and live review.
// Legacy Japanese models predate the separate material record.
module.exports = function portraitLook(extras) {
  if (extras?.galateaStyle === "jp_anime" && !extras.portraitLook)
    return {legacy:true,shadow:[.108,.203,.128],width:.0054};
  const p=extras?.portraitLook;
  if (!p || p.version!==1 || p.id!==extras.galateaStyle || p.family!=="toon") return null;
  if (!Array.isArray(p.shadow) || p.shadow.length!==3 ||
      !p.shadow.every(x=>Number.isFinite(x) && x>=0 && x<=.30) ||
      !Number.isFinite(p.width) || p.width<0 || p.width>.0054) throw Error("Invalid portrait material");
  return {legacy:false,shadow:p.shadow,width:p.width};
};
