"""Desktop-only checks. Mock serial timings are for test assertions, never results."""
import json, tempfile, unittest
from pathlib import Path
from run_board import HERE,load,info_parse,run,COUNT_KEYS
from run_frequency import prepare_project,verify_config,FREQS
from summarize_frequency import audit_run,aggregate

class MockBoard:
    """Reference-backed transport to exercise new runner/auditor, not board evidence."""
    def __init__(self,m,ref,info,freq):
        self.m=m;self.ref=ref;self.metrics=info["metrics"];self.freq=freq;self.queue=[];self.sent=0;self.fail_at=None
    def ask(self,s):
        if s=="INFO":
            return "INFO V8 {} {} v5.5.6 {} 664 298144 298144 32".format(
                self.m["model_sha256"],self.m["selection_sha256"],self.freq)
        if s.startswith("START"):return s
        if s=="END":
            return "END "+" ".join(str(self.metrics.get(k,298144)) for k in COUNT_KEYS)
        raise AssertionError(s)
    def send(self,s):
        assert not self.queue, "A new command was sent before its predecessor was acknowledged"
        lines=s.splitlines()
        assert len(lines)==1, "Pipelined commands are forbidden"
        i=int(lines[0].split()[1]);r=self.ref[i]
        assert i==self.sent, "Sequence must be exact"
        self.sent+=1
        if i==self.fail_at:
            self.queue.append("ERR invalid command or sequence")
        else:
            self.queue.append("ROW {} {} {} {} {} {} {} {} {}".format(
                i,r["action"],r["called"],r["score"],r["opportunity"],r["violation"],
                r["shadow"],r["optional"],100+20*int(r["called"])))
    def read(self):return self.queue.pop(0)

class Checks(unittest.TestCase):
    def test_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mhz in FREQS:
                p,h=prepare_project(Path(tmp),mhz)
                self.assertEqual(h,prepare_project(Path(tmp),mhz)[1])
                cfg=p/"sdkconfig"
                cfg.write_text(f'CONFIG_IDF_TARGET="esp32"\nCONFIG_ESP_DEFAULT_CPU_FREQ_MHZ={mhz}\nCONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_{mhz}=y\n# CONFIG_PM_ENABLE is not set\nCONFIG_ESPTOOLPY_FLASHSIZE="4MB"\n')
                verify_config(cfg,mhz)
                with self.assertRaises(RuntimeError):verify_config(cfg,80 if mhz!=80 else 160)
                cfg.write_text(cfg.read_text().replace("# CONFIG_PM_ENABLE is not set","CONFIG_PM_ENABLE=y"))
                with self.assertRaises(RuntimeError):verify_config(cfg,mhz)

    def test_frequency_guard(self):
        m=json.loads((HERE/"evidence/manifest.json").read_text())
        line=f'INFO V8 {m["model_sha256"]} {m["selection_sha256"]} v5.5.6 80 664 298144 298144 32'
        self.assertEqual(info_parse(line,m,expected_cpu_mhz=80)["cpu_mhz"],80)
        with self.assertRaises(RuntimeError):info_parse(line,m,expected_cpu_mhz=240)
        with self.assertRaises(RuntimeError):info_parse(line.replace("v5.5.6","DESKTOP"),m,expected_cpu_mhz=80)

    def test_mock_replay_and_audit(self):
        # Reference-backed data test (not physical). Exercise all Oman rows.
        import contextlib,io
        m,x,y,info=load(HERE/"evidence","test",5)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);b=MockBoard(m,y,info,160)
            with contextlib.redirect_stdout(io.StringIO()):
                r=run(b,m,x,y,info,5,"test",1,p,160)
            a=audit_run(p,"test",160,5,1,r,m,m["splits"]["test"])
            self.assertEqual(a["rows"],7666)
            self.assertEqual(b.sent,7666)
            self.assertEqual(r["row_batch_size"],1)
            self.assertEqual(a["nn_calls"],4926)
            self.assertEqual(a["decision_sum_us"],7666*100+4926*20)
            self.assertEqual(a["cpu_mhz"],160)
            # Reject tampered timing metadata or frequency.
            with self.assertRaises(RuntimeError):
                audit_run(p,"test",80,5,1,r,m,m["splits"]["test"])
            r["decision_us"]["sum"]+=1
            with self.assertRaises(RuntimeError):
                audit_run(p,"test",160,5,1,r,m,m["splits"]["test"])

    def test_corrupted_response_aborts_without_retry(self):
        import contextlib,io
        m,x,y,info=load(HERE/"evidence","test",0)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);b=MockBoard(m,y,info,80);b.fail_at=1296
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,"row 1296.*no automatic retry"):
                    run(b,m,x,y,info,0,"test",1,p,80)
            self.assertEqual(b.sent,1297)
            self.assertFalse((p/"test_mode0_run1.json").exists())
            self.assertEqual(len((p/"test_mode0_run1.csv").read_text().splitlines()),1297)

if __name__=="__main__":unittest.main()
