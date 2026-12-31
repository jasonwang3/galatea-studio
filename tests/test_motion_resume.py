"""Exercise the production selection loop using small in-memory worker fixtures."""
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import motion_vision as vision


class Resume(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = dict(label="半蹲", shape={"sculpt": {}}, gain=1, released=False, repairs=0,
                         regions={}, attempts=[], footMM=0, depthMM=0, last=90,
                         flags=0, crossings=0, self=0, faults={},
                         ccd={"intervals": 90, "failures": []}, material={"pass": True},
                         limb={"pass": True}, upper={"pass": True})
        self.original = self.folder/"track.bin"
        self.save(self.original, self.base)
        self.base["digest"] = sha256(self.original.read_bytes()).hexdigest()
        self.enterContext(patch("biomechanics.study", return_value={}))
        self.enterContext(patch("limb_director.diagnose", return_value=[]))
        self.enterContext(patch.object(vision, "examine", side_effect=self.examine))
        self.enterContext(patch.object(vision, "plan_repairs", return_value={
            "hip": dict(edits={"rim": .25}, reason="收拢裤缘")}))
        self.seen = []

    def save(self, file, summary):
        data = json.dumps({"summary": summary}).encode()
        file.write_bytes(len(data).to_bytes(4, "little")+data+b"payload")

    def worker(self, raw, request, sequence=None):
        if not sequence:
            return {}
        stats = dict(self.base, shape=request["shape"])
        self.save(sequence, stats)
        return stats

    def examine(self, worker, raw, track, folder, label, directory, *args):
        directory.mkdir(exist_ok=True)
        self.seen.append(directory.name)
        score = next(self.scores)
        votes = {}
        for key in set(vision.TITLES)-{"axilla"}:
            image = directory/(key+".png")
            image.write_bytes((directory.name+key).encode())
            value = score if key == getattr(self, "focus", "hip") else 90
            votes[key] = dict(score=value, observations=["视角"]*4, strokes={},
                              approved=value>=85, issue="翻边" if value<85 else "",
                              image=image.name, sha256=sha256(image.read_bytes()).hexdigest())
        return votes

    def review(self, progress=lambda _: None):
        return vision.run(self.worker, b"", {"motion":{"params":{}}, "poses":{}}, "半蹲",
                          self.folder, None, self.original, self.base, progress)

    def test_resume_preserves_best_and_does_not_repeat_the_first_review(self):
        self.scores = iter([72, 78, 81, 89])
        with patch.object(vision, "MAX_REPAIRS", 2):
            path, pending = self.review()
        self.assertFalse(pending["visual"]["approved"])
        self.assertEqual(self.review(None), (path, pending))
        path, report = self.review()
        self.assertTrue(report["visual"]["approved"])
        self.assertEqual(report["visual"]["selected"], 3)
        self.assertEqual(report["shape"]["sculpt"]["rim"], .75)
        self.assertEqual(self.review(), (path, report))
        self.assertEqual(self.seen, ["首轮", "雕刻1", "雕刻2", "雕刻3"])
        (path.parent/"雕刻3"/"hip.png").write_bytes(b"stale")
        self.assertFalse(vision.verified_selection(path.parent, report, "半蹲",
                                                  self.base["digest"], report["visual"]["calibration"]))

    def test_checkpoint_exists_before_the_next_repairer_is_called(self):
        self.scores = iter([75, 78])
        def stop_after_first(folder,label,history,selected,*args):
            if selected == 1:
                raise vision.ReviewUnavailable("暂时离线")
            return {"rim":.25},{"hip"}
        with patch.object(vision, "propose",side_effect=stop_after_first):
            with self.assertRaises(vision.ReviewUnavailable):
                self.review()
        path = self.folder/"visual7-track"/"selected.bin"
        pending = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(pending["visual"]["selected"],1)
        self.assertEqual(len(pending["visual"]["history"]),2)
        self.assertTrue(vision.verified_selection(path.parent,pending,"半蹲",self.base["digest"],
                                                  pending["visual"]["calibration"]))

        self.scores = iter([87])
        _,done = self.review(None)
        self.assertTrue(done["visual"]["approved"])
        self.assertEqual(self.seen,["首轮","雕刻1","雕刻2"])

    def test_third_repair_runs_without_user_action(self):
        self.scores = iter([77, 80, 83, 88])
        _, report = self.review()
        self.assertEqual(report["visual"]["selected"], 3)
        self.assertTrue(report["visual"]["approved"])

    def test_progress_continues_automatically_but_stagnation_stops(self):
        self.scores = iter([75, 78, 80, 79, 79])
        with patch.object(vision, "REVIEW_WINDOW", 2):
            _, report = self.review()
        self.assertEqual(len(self.seen), 5)
        self.assertIn("未改善", report["visual"]["stop"])
        self.assertEqual(report["visual"]["selected"], 2)
        self.assertEqual(report["shape"]["sculpt"]["rim"], .5)

    def test_six_failed_knee_repairs_diagnose_and_switch_across_resume(self):
        self.focus = "knee"
        self.enterContext(patch.object(vision, "matching_knee_plate", return_value=None))
        self.scores = iter([82] * 7 + [79, 87])
        proposals = [(dict(soften=i/10), {"knee"}) for i in range(1, 7)]
        def interrupt(note):
            if "第 4/10 轮" in note:
                raise vision.ReviewUnavailable("模拟中断")
        with patch.object(vision, "propose", side_effect=proposals):
            with self.assertRaises(vision.ReviewUnavailable):
                self.review(interrupt)
            path, data = self.review()
        self.assertEqual(data["visual"]["repairRounds"],9)
        rows = data["visual"]["history"]
        self.assertEqual(data["visual"]["selected"], 8)
        self.assertEqual(rows[7]["diagnosis"]["scores"], [82]*6)
        self.assertNotEqual(rows[7]["diagnosis"]["method"], rows[8]["diagnosis"]["method"])
        self.assertEqual(rows[8]["basedOn"], 0)
        self.assertEqual(rows[8]["owners"], ["knee"])
        self.assertEqual(rows[8]["strokes"]["kneeSling"], 1)
        self.assertTrue(vision.verified_selection(path.parent, data, "半蹲", self.base["digest"],
                                                  data["visual"]["calibration"]))

    def knee_budget_fixture(self, last_score):
        self.focus = "knee"
        self.scores = iter([82]*10 + [last_score])
        self.enterContext(patch.object(vision, "matching_knee_plate", return_value=None))
        self.enterContext(patch.object(vision, "propose", side_effect=[
            (dict(soften=i/10), {"knee"}) for i in range(1,7)]))
        self.enterContext(patch.object(vision, "Client", side_effect=AssertionError("unexpected paid call")))

    def test_ten_round_cap_precedes_every_planner_and_survives_reopening(self):
        self.knee_budget_fixture(81)
        path, report = self.review()
        v = report["visual"]
        self.assertFalse(v["approved"])
        self.assertEqual((v["repairLimit"],v["repairRounds"],v["selected"]),(10,10,0))
        self.assertEqual(len(v["history"]),11)
        self.assertIn("10 轮",v["stop"])
        self.assertTrue(all(r.get("diagnosis") for r in v["history"][7:]))
        with patch.object(vision,"design_rails",side_effect=AssertionError("paid planner after cap")), \
             patch.object(vision,"knee_plan",side_effect=AssertionError("new plan after cap")):
            self.assertEqual(self.review(), (path,report))
            self.assertEqual(self.review(None), (path,report))
        self.assertEqual(self.seen[-1],"雕刻10")

    def test_tenth_round_may_still_pass(self):
        self.knee_budget_fixture(86)
        path,report = self.review()
        v = report["visual"]
        self.assertEqual((v["approved"],v["selected"],v["stop"]),(True,10,"全部通过"))
        self.assertEqual(self.review(),(path,report))

    def test_interrupting_tenth_round_does_not_grant_another_round(self):
        self.knee_budget_fixture(86)
        def interrupt(note):
            if "第 10/10 轮" in note:
                raise vision.ReviewUnavailable("中断")
        with self.assertRaises(vision.ReviewUnavailable):
            self.review(interrupt)
        with patch.object(vision,"knee_plan",side_effect=AssertionError("planner ran again")):
            path,report = self.review()
        self.assertEqual(report["visual"]["repairRounds"],10)
        self.assertEqual(report["visual"]["stop"],vision.limit_reason())
        self.assertEqual(self.seen[-1],"雕刻9")

    def test_geometry_backoff_and_replans_share_the_ten_round_cap(self):
        self.focus = "knee"
        self.scores = iter([82])
        attempts = []
        def unsafe(raw,request,sequence=None):
            if sequence is None:
                return {}
            attempts.append(request["shape"])
            return dict(self.base,flags=1)
        self.worker = unsafe
        plan = ({"kneeSling":1},dict(reason="夹点集中",method="下移"))
        with patch.object(vision,"stalled",return_value=True), \
             patch.object(vision,"knee_plan",return_value=plan) as planner:
            path,report = self.review()
            self.assertEqual(self.review(),(path,report))
        v=report["visual"]
        self.assertEqual(len(attempts),10)
        self.assertEqual(planner.call_count,4)
        self.assertEqual([b["repairRound"] for b in v["blocked"]],list(range(1,11)))
        self.assertEqual(v["stop"],vision.limit_reason())
        self.assertEqual(self.seen,["首轮"])

    def test_knee_diagnosis_distinguishes_side_volume_and_crosswise_crease(self):
        def plan(issue, blocked):
            vote = dict(knee=dict(score=81, approved=False, issue=issue))
            history = [dict(strokes={"fingers": .75}, verdict=vote, veto=[]) for _ in range(7)]
            return vision.knee_plan(history, 0, blocked, self.base)
        lateral, a = plan("腱缘和肌腹起伏不足", [])
        crease, b = plan("屈膝处出现横沟和断层", [])
        self.assertNotEqual(a["method"], b["method"])
        self.assertNotEqual(lateral["foldGlide"], crease["foldGlide"])
        retry, c = plan("屈膝处出现横沟和断层", [{"strokes": dict(crease, kneeSling=.25)}])
        self.assertNotEqual(b["method"], c["method"])
        self.assertEqual(retry["fingers"], .75)

    def test_working_branch_must_protect_both_previous_and_best(self):
        def verdict(knee, calf, thigh):
            return {key: dict(score=s, approved=s>=85, issue="窝底变平" if s<85 else "")
                    for key,s in (("knee",knee),("calf",calf),("thigh",thigh))}
        best = dict(verdict=verdict(82,92,86),strokes={})
        original = dict.fromkeys((*vision.INSERTIONS, "splitCords", "deltaFair"), .6)
        last = dict(verdict=verdict(79,87,92),strokes=original,diagnosis={"depth":0})
        trial, d = vision.refine_knee([best,last],0,[],(original,{}))
        self.assertEqual(d["protected"],0)
        self.assertEqual(d["workingParent"],1)
        self.assertLess(trial["tendonSweep"],original["tendonSweep"])
        self.assertEqual(original["tendonSweep"],.6)
        proposed = verdict(86,86,87)
        self.assertEqual(vision.director.arbitrate(best["verdict"],proposed,{"knee"}), ["calf"])
        self.assertEqual(vision.director.arbitrate(last["verdict"],proposed,{"knee"}), ["thigh"])

    def test_advice_really_edits_the_working_candidate_and_skips_duplicates(self):
        best = dict(strokes={"flexContour":1},veto=[])
        vote = dict(score=79,approved=False,issue="后斜夹点",strokes={"kneeArc":.8, "hip":1})
        current = dict(stage="雕刻1", diagnosis={"unwind":True},verdict={"knee":vote},
                       strokes={"flexContour":.24,"kneeSling":1,"kneeArc":.3},veto=[])
        def follow(blocked):
            return vision.follow_knee_advice([best,current],0,blocked,"抬膝",{},[],[vote])
        a,d = follow([])
        self.assertEqual(a,{"flexContour":.24,"kneeSling":1,"kneeArc":1})
        self.assertEqual((d["protected"],d["workingParent"]),(0,1))
        b,_ = follow([{"strokes":a}])
        self.assertEqual(b["kneeArc"],.7)
        self.assertIsNone(follow([{"strokes":a},{"strokes":b}]))
        current["veto"] = ["thigh"]
        self.assertIsNone(follow([]))
        self.assertEqual(best["strokes"],{"flexContour":1})

    def test_blocked_arc_changes_direction_even_when_review_requests_more(self):
        knee = dict(score=81, approved=False, issue="后斜夹点", strokes={"kneeArc":.8})
        best = dict(strokes={"flexContour":1},veto=[],verdict={"knee":knee})
        current = dict(stage="雕刻1", diagnosis={"unwind":True}, verdict={"knee":knee},
                       strokes={"flexContour":.24,"kneeSling":1,"kneeArc":.3}, veto=[])
        block = dict(strokes=dict(current["strokes"],kneeArc=1), regions=["profile"],
                     diagnosis={"workingParent":1,"suggested":{"kneeArc":.7}})
        rows = [best, current]
        self.assertIsNone(vision.follow_knee_advice(rows,0,[block],"抬膝",{},[],[knee]))
        a,d = vision.knee_plan(rows,0,[block],self.base,"抬膝")
        self.assertEqual((a["ringShear"],a["kneeArc"],d["ringVariant"]),(1,0,1))
        self.assertIn("上限",d["reason"])
        b,_ = vision.knee_plan(rows,0,[block,dict(strokes=a,diagnosis=d)],self.base,"抬膝")
        self.assertLess(b["ringTurn"],.5)
        self.assertGreater(a["ringTurn"],.5)
        self.assertEqual(best["strokes"],{"flexContour":1})

    def test_thigh_veto_on_shear_moves_transition_to_calf(self):
        knee = dict(score=80, approved=False, issue="正后横沟，外侧斜沟明显")
        best = dict(strokes={"fingers":1},veto=[],verdict={"knee":knee})
        current = dict(stage="雕刻1", diagnosis={"ringVariant":1}, verdict={"knee":knee},
                       strokes={"kneeSling":1,"ringShear":1}, veto=["thigh"])
        rows = [best,current]
        plan = vision.knee_plan(rows,0,[],self.base,"抬膝")
        trial,d = vision.refine_knee(rows,0,[],plan)
        self.assertEqual((trial["longJoin"],trial["ringShear"],trial["fingers"]),(1,0,1))
        self.assertIn("大腿",d["reason"])
        blocked = [dict(strokes=trial,diagnosis=d)]
        next_trial,_ = vision.knee_plan(rows,0,blocked,self.base,"抬膝")
        self.assertNotEqual(next_trial, trial)

    def test_crest_refinement_uses_the_supported_geometry_and_reserves_profile_space(self):
        knee = dict(score=80, approved=False, issue="腱缘平滑",strokes={"cordRelief":.72})
        best = dict(strokes={},veto=[],verdict={"knee":knee})
        current = dict(stage="雕刻1", diagnosis={"joinVariant":1}, verdict={"knee":knee},
                       strokes={"kneeSling":1,"longJoin":1,"calfLift":.65,"pitDepth":.55},
                       kneeHold={"profile":[10.13]},veto=[])
        rows = [best,current]
        trial,d = vision.knee_plan(rows,0,[],self.base,"抬膝")
        self.assertEqual((d["workingParent"],d["protected"]),(1,0))
        self.assertEqual(trial["crestHeight"],.72)
        self.assertLess(trial["pitDepth"],.55)
        self.assertEqual(current["strokes"]["pitDepth"],.55)
        current["veto"] = ["thigh"]
        other,_ = vision.knee_plan(rows,0,[],self.base,"抬膝")
        self.assertNotIn("crestHeight",other)

    def test_soft_side_and_pinched_rim_can_switch_out_of_strip_repairs(self):
        knee = dict(score=80,approved=False,issue="后斜集中，肌腱平滑",strokes={})
        best = dict(strokes={},verdict={"knee":knee},veto=[])
        base = dict(strokes=dict(longJoin=1,kneeSling=1,deltaFair=.78),verdict={"knee":knee},
                    veto=[],diagnosis=dict(joinVariant=1))
        repair = dict(base,diagnosis=dict(rails=[[.5,.4,.31,.32,.26,.19,.28]]))
        rows = [best,base,repair,repair,repair]
        trial,d = vision.knee_plan(rows,0,[],self.base,"抬膝")
        self.assertEqual((d["hingeVariant"],d["workingParent"]),(1,1))
        self.assertEqual(trial["deltaFair"],base["strokes"]["deltaFair"])
        self.assertEqual(trial["hingeScale"],1)
        self.assertTrue(all(0<=trial[k]<=1 for k in vision.HINGE))
        self.assertEqual(vision.refine_knee(rows,0,[],(trial,d)),(trial,d))
        switched,_ = vision.knee_plan(rows,0,[dict(strokes=trial,diagnosis=d)],self.base,"抬膝")
        self.assertNotEqual(switched["hingeTilt"],trial["hingeTilt"])

    def test_repairer_draws_local_strips_only_on_verified_evidence(self):
        history = []
        for i in range(7):
            p = self.folder/("雕刻"+str(i) if i else "首轮")/"knee.png"
            p.parent.mkdir()
            p.write_bytes(bytes([i]))
            vote = dict(score=82,approved=False,issue="膝窝圆弧",observations=["观察"]*4,
                        sha256=sha256(p.read_bytes()).hexdigest())
            history.append(dict(stage=p.parent.name,verdict={"knee":vote},veto=[],
                                diagnosis={"joinVariant":1} if i==2 else {"crestVariant":1},
                                strokes={"kneeSling":1,"longJoin":1,"calfLift":.5}))
        def design(rows,blocked=(),**more):
            text = json.dumps(dict(reason="沿内侧托起",rails=rows,**more))
            with patch("motion_vision.Client.call",return_value=(text,None)):
                return vision.design_rails(self.folder,"抬膝",history,0,list(blocked))
        strips = [[-.9,-.5,.4,.8,.5,.8,-.2],[.82,.5,-.2,.32,.4,.2,.5]]
        self.assertIsNone(design(strips,score=90))
        self.assertIsNone(design([strips[0]*2]))
        self.assertIsNone(design(strips*3))
        for x in (True,1.1,float("nan"),"1"):
            self.assertIsNone(design([strips[0][:-1]+[x]]))
        trial,d = design(strips)
        self.assertEqual((d["workingParent"],d["protected"]),(2,0))
        self.assertEqual(trial["rail1U"],.82)
        self.assertNotIn("railScale",history[2]["strokes"])
        self.assertIsNone(design(strips[::-1],[dict(stage="雕刻1",diagnosis=d)]))
        p.write_bytes(b"stale")
        with self.assertRaises(vision.ReviewUnavailable):
            design(strips)

    def test_independent_fold_details_keep_the_best_and_avoid_blocked_trials(self):
        fields = (*vision.INSERTIONS, "guidedCords", "foldContact", "deltaFair")
        fit = dict.fromkeys(fields, .5) | {"kneeSling": 1}
        def row(score, controls, veto):
            knee = dict(score=score, approved=False, issue="夹点与肌腹起伏不足")
            return dict(strokes=controls, verdict={"knee":knee}, veto=veto)
        best = row(82, {}, [])
        parent = row(80, fit, ["thigh"])
        history = [best, parent]
        trial, d = vision.knee_plan(history,0,[],self.base)
        self.assertEqual((d["workingParent"],d["protected"]),(1,0))
        self.assertTrue(d["finish"])
        self.assertTrue(all(0 < trial[k] <= 1 for k in vision.DETAILS))
        self.assertLess(trial["cordLift"],fit["cordLift"])
        second, _ = vision.knee_plan(history,0,[dict(strokes=trial)],self.base)
        self.assertNotEqual(second["pitInset"],trial["pitInset"])
        self.assertEqual(best["strokes"],{})
        self.assertEqual(fit["cordLift"],.5)

    def test_trial_rejected_if_it_loses_either_reference_in_production(self):
        self.focus = "knee"
        self.scores = iter([82, 80, 79, 86, 87])
        self.enterContext(patch.object(vision, "REVIEW_WINDOW", 1))
        self.enterContext(patch.object(vision, "matching_knee_plate", return_value=None))
        self.enterContext(patch.object(vision, "propose", return_value=({"soften":.5},{"knee"})))
        self.enterContext(patch.object(vision, "retune_knee", side_effect=lambda *args: args[-1]))
        fields = (*vision.INSERTIONS, "deltaFair", "splitCords")
        method = dict.fromkeys(fields,.6) | {"kneeSling":1}
        self.enterContext(patch.object(vision, "knee_plan", return_value=(method, {"method":"修腱峰","reason":"过平"})))
        def examine(*args):
            votes = self.examine(*args)
            i = len(self.seen)-1
            if i == 2:
                votes["knee"]["issue"] = "窝底变平"
                votes["thigh"]["score"] = 92
            if i == 3:
                votes["calf"]["score"], votes["thigh"]["score"] = 86, 87
            return votes
        with patch.object(vision, "examine", side_effect=examine):
            _, report = self.review()
        trial = report["visual"]["history"][3]
        self.assertEqual(trial["diagnosis"]["workingParent"],2)
        self.assertEqual(trial["veto"],["calf","thigh"])
        self.assertEqual(report["visual"]["selected"],4)

    def test_retuning_uses_verified_evidence_and_cannot_change_the_acceptance_rules(self):
        history = []
        for i in range(7):
            path = self.folder/("雕刻"+str(i) if i else "首轮")/"knee.png"
            path.parent.mkdir()
            path.write_bytes(bytes([i]))
            knee = dict(score=80, sha256=sha256(path.read_bytes()).hexdigest(), observations=["局部"]*4,
                        approved=False, issue="后斜尖折")
            history.append(dict(verdict={"knee":knee}, strokes={}, veto=[], stage=path.parent.name,
                                diagnosis={"method":"拉开腱缘"}))
        plan = (dict.fromkeys(vision.INSERTIONS,.5), {"method":"内侧滑移"})
        def tune(edits):
            reply = json.dumps(dict(controls=edits, reason="错开双腱"))
            with patch("motion_vision.Client.call", return_value=(reply, None)):
                return vision.retune_knee(self.folder, "抬膝", history, 0, [], plan)
        self.assertEqual(tune({"score":90}),plan)
        self.assertEqual(tune({"cordLift":.95}),plan)
        strokes, diagnosis = tune({"cordLift":.7})
        self.assertEqual(strokes["cordLift"],.7)
        self.assertEqual(diagnosis["analysis"],"错开双腱")
        path.write_bytes(b"changed")
        with self.assertRaises(vision.ReviewUnavailable):
            tune({"cordLift":.62})

    def test_detail_tiles_keep_every_pixel_in_all_groups_of_both_boards(self):
        from PIL import Image
        paths = []
        for i in range(2):
            image = Image.new("RGB", (1417, 3192), "#123456")
            for j in range(9):
                image.paste((i,j,255), (0,j*355,1417,j*355+352))
            paths.append(self.folder/f"board-{i}.png")
            image.save(paths[-1])
        with vision.native_groups(paths) as groups:
            self.assertEqual(len(groups),6)
            for i,path in enumerate(groups):
                with Image.open(paths[i//3]) as board, Image.open(path) as group:
                    top = (i%3)*1065
                    self.assertEqual(group.tobytes(),board.crop((0,top,1417,top+1062)).tobytes())
        self.assertTrue(all(not f.exists() for f in groups))

    def test_old_knee_reference_can_only_be_extended_with_identical_original_rows(self):
        from PIL import Image
        first = self.folder/"knee.png"
        old = Image.new("RGB", (1417, 1062), "#b5cbcc")
        old.save(first)
        prior = first.read_bytes()
        replay = Image.new("RGB", (1417, 3192), "#ffffff")
        replay.paste(old)
        extra = self.folder/"extended.png"

        def render(raw, request, export, track):
            self.assertTrue(export and request["kneeContext"] and request["kneeLighting"])
            self.assertEqual(track, self.original)
            replay.save(Path(request["plateDir"])/"knee.png")
            return dict(frames=[21, 40, 61])

        args = render, b"", self.original, self.folder, extra
        self.assertEqual(vision.matching_knee_plate(*args), extra)
        digest = sha256(extra.read_bytes()).digest()
        replay.putpixel((0,0), (50,50,50))
        with self.assertRaises(vision.ReviewUnavailable):
            vision.matching_knee_plate(*args)
        self.assertEqual(sha256(extra.read_bytes()).digest(), digest)
        self.assertEqual(first.read_bytes(), prior)

    def test_interrupted_planning_keeps_a_resumable_checkpoint(self):
        self.scores = iter([79, 89])
        with patch.object(vision, "plan_repairs", side_effect=TimeoutError):
            with self.assertRaises(vision.ReviewUnavailable):
                self.review()
        _, report = self.review()
        self.assertTrue(report["visual"]["approved"])
        self.assertEqual(self.seen, ["首轮", "雕刻1"])

    def test_repeated_combination_is_split_by_owner(self):
        prior = dict(strokes={}, plans=[dict(hip=dict(edits={"rim": .5}), ankle=dict(edits={"ankle": .3}))],
                     verdict=dict(hip=dict(score=76), ankle=dict(score=82)))
        attempted = dict(rim=.5, ankle=.3)
        strokes, keys = vision.distinct_proposal(prior, attempted, [prior, dict(strokes=attempted)], [])
        self.assertEqual((strokes, keys), ({"rim": .5}, {"hip"}))

    def test_repeated_failed_owners_are_isolated_and_rotated(self):
        tasks = {"knee": {}, "fingers": {}}
        votes = dict(knee=dict(score=82, approved=False), fingers=dict(score=80, approved=False))
        history = [dict(verdict=votes) for _ in range(3)]
        self.assertEqual(set(vision.focus_tasks(tasks, history, 2)), {"fingers"})
        history.append(dict(verdict=votes, owners=["fingers"]))
        self.assertEqual(set(vision.focus_tasks(tasks, history, 2)), {"knee"})
        history[-1]["owners"].append("thigh")
        self.assertEqual(set(vision.focus_tasks(tasks, history, 2)), {"knee"})

    def test_joint_retry_preserves_working_knee_and_brackets_unsafe_hem(self):
        plan = {"knee": {"edits": {"cordBlend": .5}, "局部有效累计量": {"cordBlend": .5}},
                "hip": {"edits": {"outerHem": 1}}}
        prior = dict(strokes={}, plans=[plan])
        proposal = dict(cordBlend=.5, outerHem=1)
        local = dict(strokes=dict(proposal, outerHem=.25), owners=["hip", "knee"],
                     verdict={"knee": {"approved": True}})
        rejected = [dict(strokes=dict(proposal, outerHem=x)) for x in (1, .5)]
        candidate, owners = vision.distinct_proposal(prior, proposal, [prior, local], rejected)
        self.assertEqual(candidate, {"cordBlend": .5, "outerHem": .375})
        self.assertEqual(owners, {"hip","knee"})
        for row in rejected:
            row["regions"] = ["gap"]
        self.assertEqual(vision.distinct_proposal(prior, proposal, [prior, local], rejected)[0], proposal)
        for row in rejected:
            row["hemSolver"] = 2
        self.assertEqual(vision.distinct_proposal(prior, proposal, [prior, local], rejected)[0], candidate)

    def test_separate_finger_adjustment_avoids_previously_passed_skin(self):
        votes = dict(fingers=dict(score=80, approved=False, issue="外张"), thigh=dict(score=90, approved=True))
        start = dict(stage="首轮", strokes={"proportion": 1}, verdict=votes, trace=[], panel={})
        failed = dict(start, owners=["fingers"], basedOn=0, strokes={"fanGrip": 1}, veto=["thigh"],
                      verdict=dict(votes, thigh=dict(score=82, approved=False, issue="过渡")))
        lengths = {s+k:v for s in "LR" for k,v in [("1",77),("4",88)]}
        plan = dict(fingers=dict(reason="单独调整指骨", edits={"looseFist": 1}))
        with patch.object(vision, "finger_lengths", return_value=lengths), \
                patch.object(vision, "plan_repairs", return_value=plan) as repair:
            trial = vision.route(self.folder, "抬膝", [start, failed], 0, b"")
        self.assertEqual(set(repair.call_args.args[4]), {"fingers"})
        self.assertEqual(set(repair.call_args.args[4]["fingers"]["allowed"]), {"looseFist"})
        self.assertEqual(trial, {"proportion": 1, "looseFist": 1})

    def test_when_one_area_has_no_safe_proposal_another_can_still_run(self):
        votes = {k: dict(score=v, approved=False, issue="形体") for k,v in (("hip",80),("ankle",83))}
        history = [dict(stage=str(i), strokes={}, verdict=votes, trace=[], panel={}) for i in range(3)]
        steps = [dict(hip=dict(reason="缺少安全调整", edits={})),
                 dict(ankle=dict(reason="保留脚底", edits={"ankle": .3}))]
        with patch.object(vision, "plan_repairs", side_effect=steps) as repair:
            trial = vision.propose(self.folder, "抬膝", history, 2, b"", [])
        self.assertEqual(trial, ({"ankle": .3}, {"ankle"}))
        self.assertEqual([set(c.args[4]) for c in repair.call_args_list], [{"hip"}, {"ankle"}])

    def test_same_two_plates_reuse_judgement_even_when_other_edits_differ(self):
        import asyncio
        previous = self.folder/"首轮"
        previous.mkdir()
        (previous/"hip.png").write_bytes(b"previous")
        vote = dict(score=82, observations=["原证据"] * 4, issue="翘尖", approved=False,
                    image="hip.png", sha256=sha256(b"change").hexdigest(), strokes={"rim": .7})
        with patch.object(vision, "judge", return_value=vote) as judge:
            for i in (1, 2):
                stage = self.folder/f"雕刻{i}"
                stage.mkdir()
                (stage/"hip.png").write_bytes(b"change")
                rows = asyncio.run(vision.review(self.folder, "半蹲", stage, ["hip"], previous))
                self.assertEqual(rows["hip"]["score"], 82)
            self.assertTrue(rows["hip"]["reused"])
            self.assertEqual(judge.await_count, 1)
            (previous/"hip.png").write_bytes(b"new reference")
            asyncio.run(vision.review(self.folder, "半蹲", stage, ["hip"], previous))
            self.assertEqual(judge.await_count, 2)

    def test_agent_failure_drains_active_reviews_and_saves_completed_votes(self):
        import asyncio
        directory = self.folder/"首轮"
        directory.mkdir()
        keys = ["hip", "thigh", "ankle", "calf"]
        for key in keys:
            (directory/(key+".png")).write_bytes(key.encode())
        async def inspect(key, label, image, previous):
            await asyncio.sleep(0)
            if key == "hip":
                raise RuntimeError("中断")
            await asyncio.sleep(0)
            return dict(score=88, observations=["视角"]*4, approved=True, strokes={}, issue="",
                        image=image.name, sha256=sha256(image.read_bytes()).hexdigest())
        with patch.object(vision, "judge", side_effect=inspect) as judge:
            with self.assertRaisesRegex(RuntimeError, "中断"):
                asyncio.run(vision.review(self.folder, "抬膝", directory, keys))
        self.assertEqual(judge.await_count, 3)
        self.assertEqual({p.stem for p in directory.glob("*.json")}, {"thigh", "ankle"})

    def test_publishing_only_updates_the_approved_action_on_the_same_model(self):
        import desktop
        import rigging
        self.scores = iter([92])
        clip, report = self.review()
        path = self.folder/"sculta-v10.glb"
        path.write_bytes(b"mesh")
        audit = dict(sha256=sha256(b"mesh").hexdigest(), revision=path.stem,
                     rig=dict(poses={}, motion=dict(params={}), actions={"抬膝": "other"}))
        _, _, _, source = rigging.action_inputs(b"mesh", audit["rig"], "半蹲", self.folder)
        source.write_bytes(self.original.read_bytes())
        report["source"] = sha256(source.read_bytes()).hexdigest()
        with patch.object(desktop, "model_for", return_value=(path, audit)):
            with self.assertRaisesRegex(ValueError, "来源已更换"):
                desktop.publish_action("b", "h", path, "outdated", clip, report)
            desktop.publish_action("b", "h", path, audit["sha256"], clip, report)
        saved = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(saved["rig"]["actions"], {"抬膝": "other", "半蹲": report})
        self.assertEqual(path.read_bytes(), b"mesh")

    def test_lost_neighbour_goes_back_to_its_own_repairer(self):
        original = dict(ankle=dict(approved=False, score=82), hip=dict(approved=True, score=88))
        after = dict(ankle=dict(approved=True, score=89), hip=dict(approved=False, score=83, issue="卷边"))
        history = [dict(stage="首轮", strokes={}, verdict=original, trace=[], panel={}),
                   dict(stage="雕刻1", strokes={"ankle": .3}, owners=["ankle"], basedOn=0,
                        verdict=after, trace=[], panel={}, veto=["hip"])]
        plan = dict(ankle=dict(reason="改善踝部", edits={"ankle": .3}),
                    hip=dict(reason="裤缘复检", edits={"rim": .5}))
        with patch.object(vision, "plan_repairs", return_value=plan) as repair:
            candidate = vision.route(self.folder, "抬膝", history, 0, b"")
        self.assertEqual(candidate, {"ankle": .3, "rim": .5})
        self.assertFalse(repair.call_args.args[3]["hip"]["approved"])
        self.assertTrue(history[0]["verdict"]["hip"]["approved"])
        self.assertEqual(history[0]["strokes"], {})

    def test_one_direction_corrections_respect_endpoints(self):
        tweaks = {"settle": -1, "foldSpread": .9, "tendonArc": -1, "fanGrip": .5, "palmArc": -.8}
        result = vision.next_strokes(dict(foldSpread=.65, fanGrip=.9),
                                     {"knee": dict(approved=False, strokes=tweaks)})
        self.assertEqual(result, {"foldSpread":1, "fanGrip":1, "palmArc":0, "settle":0, "tendonArc":0})

    def test_hand_only_gain_keeps_failed_leg_evidence_on_identical_lower_body(self):
        votes = dict(knee=dict(score=81, approved=False, issue="夹点"), thigh=dict(score=86, approved=True))
        trace = [dict(frame=41, source="shape", bends=dict(final=15))]
        base = dict(stage="首轮", strokes={}, verdict=votes, trace=trace, panel={})
        trial = dict(base, basedOn=0, strokes={"flexContour": 1}, owners=["knee"], veto=["thigh"],
                     verdict=dict(votes, thigh=dict(score=82, approved=False, issue="沟痕")))
        current = dict(base, strokes={"fingerLag": 1}, owners=["fingers"], basedOn=0)
        with patch.object(vision,"plan_repairs",return_value={}) as plan:
            vision.route(self.folder, "抬膝", [base, trial, current], 2, b"")
            self.assertEqual(set(plan.call_args.args[4]), {"knee", "thigh"})
            self.assertTrue(current["verdict"]["thigh"]["approved"])
            current["strokes"]["patella"] = .25
            vision.route(self.folder, "抬膝", [base, trial, current], 2, b"")
            self.assertEqual(set(plan.call_args.args[4]), {"knee"})

    def test_skinning_residual_allows_only_the_post_skin_surface_adjustment(self):
        row = dict(stage="雕刻1", strokes={"pitBlend": 1}, panel={},
                   trace=[dict(frame=41, source="skin", bends=dict(final=10))],
                   verdict={"knee": dict(score=81, approved=False, issue="夹点")})
        edits = dict(knee=dict(reason="沿腱缘转折软化", edits={"cordBlend": 1}))
        with patch.object(vision, "plan_repairs", return_value=edits) as plan:
            candidate = vision.route(self.folder, "抬膝", [row], 0, b"")
        self.assertEqual(set(plan.call_args.args[4]["knee"]["allowed"]), {"cordBlend", "cordRelief"})
        self.assertEqual(candidate, {"pitBlend": 1, "cordBlend": 1})

    def test_stalled_knee_switches_method_once_without_repeating_blocked_solutions(self):
        base = dict(stage="首轮", strokes={"pitBlend": 1, "flexContour": 1}, panel={},
                    trace=[dict(frame=41, source="skin", bends=dict(final=10))],
                    verdict={"knee": dict(score=81, approved=False, issue="夹点")})
        trial = dict(base, basedOn=0, veto=[], owners=["knee"], strokes={"cordRelief": 1})
        history = [base, trial]
        self.assertEqual(vision.next_knee_method(history, 0, []), "kneeArc")
        blocked = [dict(strokes=dict(kneeArc=1))]
        self.assertEqual(vision.next_knee_method(history, 0, blocked), "kneeFair")
        history.append(dict(trial, strokes={"kneeFair": .5}))
        self.assertEqual(vision.next_knee_method(history, 0, blocked), "rebalance")
        with patch.object(vision, "plan_repairs", return_value={}) as plan:
            vision.route(self.folder, "抬膝", history, 0, b"", blocked=blocked)
            task = plan.call_args.args[4]["knee"]
        self.assertEqual(set(task["推荐累计量"]),set(task["allowed"]))
        history.append(dict(trial, strokes=task["推荐累计量"]))
        self.assertIsNone(vision.next_knee_method(history, 0, blocked))
        base["verdict"]["knee"]["approved"] = True
        self.assertIsNone(vision.next_knee_method(history[:2], 0, []))

    def test_owner_veto_does_not_discard_its_own_post_skin_controls(self):
        base = dict(stage="首轮", strokes={"pitBlend":1}, panel={},
                    trace=[dict(frame=41,source="skin",bends={"final":10})],
                    verdict={"knee":dict(score=82,approved=False,issue="夹点")})
        later = dict(base, basedOn=0, owners=["knee","thigh"], strokes={"cordBlend":1}, veto=["knee"])
        with patch.object(vision,"plan_repairs",return_value={}) as plan:
            vision.route(self.folder, "抬膝", [base, later], 0, b"")
        self.assertIn("cordBlend",plan.call_args.args[4]["knee"]["allowed"])

    def test_deep_flexion_retries_only_after_relaxing_each_surface_layer(self):
        start = dict(pitBlend=1, cordBlend=.5, flexContour=1)
        base = dict(stage="首轮", strokes=start, panel={},
                    trace=[dict(frame=41,source="skin",bends={"final":10})],
                    verdict={"knee":dict(score=82,approved=False,issue="偏圆")})
        history = [base]
        def trial(**strokes):
            history.append(dict(base, basedOn=0, owners=["knee"], strokes=dict(start, **strokes), veto=[]))
        trial(cordRelief=1)
        trial(kneeArc=1)
        trial(kneeFair=.5)
        trial(foldSpread=1, tendonArc=1, flexContour=0)
        with patch.object(vision,"plan_repairs",return_value={}) as plan:
            def route():
                vision.route(self.folder, "抬膝", history, 0, b"")
                return plan.call_args.args[4]["knee"]
            trial(pitBlend=.8)
            self.assertNotIn("推荐累计量",route())
            trial(cordBlend=.4)
            self.assertEqual(route()["推荐累计量"], {"kneeFair":1})
            trial(kneeFair=1)
            self.assertNotIn("推荐累计量",route())
