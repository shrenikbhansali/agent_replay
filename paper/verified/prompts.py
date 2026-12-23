"""Expose representative requests from the same formatter used for training and testing."""
import ast
import sys
import textwrap

def tables(api):
    src=api["ROOT"]/"src"
    def constant(filename,name):
        module=ast.parse(api["record"](src/filename).read_text())
        node,=[k for k in module.body if isinstance(k,ast.Assign) and any(
            isinstance(t,ast.Name) and t.id==name for t in k.targets)]
        return ast.literal_eval(node.value)
    def wrap(value):
        assert value.isascii() and "\\end{verbatim}" not in value
        return "\n".join(textwrap.fill(t,width=80,break_long_words=False,
                         break_on_hyphens=False) for t in value.splitlines())
    sys.path.insert(0,str(src))
    try:
        import atlas1066 as task
        assert api["record"](src/"atlas1066.py")==src/"atlas1066.py"
        system=constant("cxlearn938.py","SYSTEM")
        intro=constant("parent943.py","HEAD")
        assert constant("parent943.py","CAP")==160
        item=api["result"]("1066/task")["task"]["Dual"][0]
        req=task.prompt(item,0,1,0)
        y=task.form(task.intended(item,0,1))
        assert item["key"]=="49_63" and y==task.form(task.intended(item,1,0))
        assert y!=task.form(task.intended(item,0,0))
        assert task.prompt(item,1,1,1).split("Previous export: ")[1]==req.split("Previous export: ")[1]
        assert "BBOX" in y and "WIDTH" in y
        api["table"]("maprequest",[r"\begin{verbatim}",wrap(system),"",wrap(req),"",wrap(y),r"\end{verbatim}"])
        api["table"]("dialogueintro",[r"\begin{verbatim}",wrap(intro),r"\end{verbatim}"])
    finally:
        sys.path.pop(0)
    stream=api["load"](api["P"]/"942/stream.json")
    assert len(stream["books"]["0"])==23
    for k,trials,dialogs in (("teach",377,160),("wave1",733,320),("dev_eval",730,320)):
        assert len(stream[k])==trials and len(set(x["dialogue"] for x in stream[k]))==dialogs
    assert len(stream["archive"])==40
    assert len({x["dialogue"] for k in ("teach","wave1","dev_eval") for x in stream[k]})==800
    assert not ({x["key"] for x in stream["archive"]}-{x["key"] for x in stream["teach"]})

