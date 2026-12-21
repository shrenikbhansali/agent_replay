"""Use the actual 28-level evaluation list for flat AgentBoard baby IDs."""
import recheck502 as r
import ast
def ordered():
    game,levels=r.g.baby()
    cfg=r.g.HOME.parent/'eval_configs/main_results_all_tasks.yaml'
    [row]=[s for s in cfg.read_text().splitlines()if s.strip().startswith('game_level:')]
    n=ast.literal_eval(row.split(':',1)[-1])
    assert len(n)==len(set(n))==28
    return game,{j+1:levels[x]for j,x in enumerate(n)}
def run():
    cfg=r.g.HOME.parent/'eval_configs/main_results_all_tasks.yaml'
    with r.tempfile.TemporaryDirectory() as where:
        r.unpack(where);r.random.seed(120)
        r.baby=ordered
        a=r.grid()
    a['check']={f.name:r.sha(f)for f in [r.Path(__file__),cfg,r.Path(r.__file__)]}
    print(r.put(r.OUT/'baby.json',a))
if __name__=='__main__':
    r.os.umask(0o077);run()
