// The desktop returns newest-first runs. Group for display only. Each run keeps its own
// stages, files and controls, even when several head versions share the same body.
function characterHistory(runs) {
  const bodies = new Map();
  const byIdentity = new Map();
  const key = run => JSON.stringify([run.name, run.body_identity]);
  for (const run of runs) {
    if (run.target !== "body" || !run.body_identity || run.mode === "expression") continue;
    bodies.set(run.id, run);
    // An ambiguous legacy match must never pick a body just because it is newer.
    const identity = key(run);
    byIdentity.set(identity, byIdentity.has(identity) ? null : run);
  }

  const records = new Map();
  const byRun = new Map();
  for (const run of runs) {
    let body = run.target === "body" ? run : null;
    if (!body && run.body_identity && run.mode !== "expression") {
      if (run.body_id) {
        const source = bodies.get(run.body_id);
        if (source?.head_id === run.id && source.body_identity === run.body_identity) body = source;
      } else if (run.source_body_id) {
        const source = bodies.get(run.source_body_id);
        if (source?.body_identity === run.body_identity) body = source;
      } else {
        body = byIdentity.get(key(run));
      }
    }
    const id = body?.id || run.id;
    if (!records.has(id)) {
      // A detached head keeps its own reviewed model, never another version's body.
      const archivedModel = !body && !!run.model_available && !!run.model_ready;
      records.set(id, { id, body, heads: [], created: run.created, archivedModel });
    }
    const record = records.get(id);
    if (run.target !== "body") record.heads.push(run);
    byRun.set(run.id, record);
  }
  return { records: [...records.values()], byRun };
}

// Old drafts remain available in the version list, but aren't current after a refinement.
function fileAt(run, stage) {
  if (run.accepted[stage]) return run.accepted[stage];
  if (stage === run.i && run.pending) return run.pending;
  const since = run.stage_since?.[stage] ?? 0;
  return run.events?.findLast((event, index) => index >= since && event.i === stage)?.file;
}

function previewStage(run) {
  // While drawing the next stage keep the last accepted base in view.
  return !fileAt(run, run.i) && run.accepted[run.i - 1] ? run.i - 1 : run.i;
}
