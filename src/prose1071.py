"""Prose-only local conventions and the action taken under each possible presentation."""
import datetime as dt
import itertools,sys
from pathlib import Path
import exec1071 as service
import weather1071 as w
from weather1071 import ROOT,hx,sha,dump
from exec1071 import FIELD,OPERATIONS,FORMS
HERE=Path(__file__).resolve()
OUT=ROOT/"results/program/1071/fixtures.json"
PROFILES=((0,0),(0,1),(1,0),(1,1))
DESIGN={
"Window":("Export a window of historical weather records.",
  'Integer "start" and "stop" are row numbers beginning at zero. The start row is always included. '
  'The string "format" may be "csv", "json", "tsv" or "txt".'),
"Swatch":("Make a square color swatch.",
  'The array "channels" contains three integers between 0 and 255. The integer "side" gives the edge length in pixels.'),
"Daily":("Export a daily weather record.",
  'The string "date" has two two-digit numbers and a four-digit year, separated by slashes. '
  'The string "format" may be "csv", "json", "tsv" or "txt".'),
"UTC":("Convert a requested local time to an instant in UTC.",
  'The string "day" gives the local date as year-month-day. The string "clock" gives the local time on a '
  '24-hour clock as hours and minutes separated by a colon. The local zone is specified as an integer number of hours in "offset".')
}
# Historical vs current prose use distinct language. Index one is a separate wording panel.
WORDS={
"Window":(
 (("The stop value was the number of the last row in the report.",
   "The stop value was the number of the first row left out of the report."),
  ("The export includes the row indicated by stop.",
   "The export ends just before the row indicated by stop.")),
 (("Reading continued through the stop row.",
   "Reading ceased on reaching the stop row, which was skipped."),
  ("Set stop to the final record that you want.",
   "Set stop to the record immediately following the final one you want."))),
"Swatch":(
 (("The first byte represented red, the middle one green and the last one blue.",
   "The first byte represented blue, the middle one green and the last one red."),
  ("Supply red first, then green, then blue.",
   "Supply blue first, then green, then red.")),
 (("The sequence began with the red intensity and ended with the blue intensity. Green went in between.",
   "The sequence began with the blue intensity and ended with the red intensity. Green went in between."),
  ("Place green between red on the left and blue on the right.",
   "Place green between blue on the left and red on the right."))),
"Daily":(
 (("The month came first, followed by the day and year.",
   "The day came first, followed by the month and year."),
  ("Give the month before the day of the month. End with the year.",
   "Give the day of the month before the month. End with the year.")),
 (("In the old date, the middle part was the day number and the left part was the month.",
   "In the old date, the middle part was the month and the left part was the day number."),
  ("Write the year last, with the day immediately to its left and the month at the beginning.",
   "Write the year last, with the month immediately to its left and the day at the beginning."))),
"UTC":(
 (("The offset was positive for zones east of Greenwich and negative to the west.",
   "The offset was positive for zones west of Greenwich and negative to the east."),
  ("A positive offset puts the local clock ahead of UTC. A negative offset puts it behind.",
   "A positive offset puts the local clock behind UTC. A negative offset puts it ahead.")),
 (("The time there was found by adding the given hours to UTC.",
   "The time there was found by subtracting the given hours from UTC."),
  ("Use negative numbers west of Greenwich and positive numbers east of it.",
   "Use negative numbers east of Greenwich and positive numbers west of it.")))
}
EDITS={
"Window":("I need those same records in {} this time.","Keep exactly the same rows and send me {} instead.",
          "Make another export of that same window. Please use {} for the file."),
"Swatch":("I'd like that same color on a square with a side of {} pixels.",
          "Keep the color and make it {} pixels wide, still square.",
          "Please export that swatch again, {} pixels on each side. Keep its exact color."),
"Daily":("Can I get that same day's report as {} instead?","Send the same day in {} this time.",
         "I need {} for the date in the earlier export."),
"UTC":("What would {} local time be in UTC for the same day and zone?",
       "Use {} on the same local date. Same time zone as before.",
       "Please convert another local time, {}. Keep the zone and date the same.")
}
def pins():
    return w.pins([HERE,service.HERE,w.HERE,w.TABLE,w.REF,w.DLY,w.DOC])
def unpack(x,world,profile,edit=-1):
    op=x["op"];target=x["objects"][world];h=x["old"] if edit<0 else x["edits"][edit]
    assert profile in (0,1) and 0<=world<len(x["objects"])
    if op=="Window":a=dict(start=target[0],stop=target[1]+profile)
    elif op=="Swatch":a=dict(channels=list(target[::1-2*profile]))
    elif op=="Daily":
        yr,mo,day=target.split("-");a=dict(date="/".join(([mo,day] if not profile else [day,mo])+[yr]))
    elif op=="UTC":a=dict(offset=target[1]*(1-2*profile),day=target[0])
    else:raise ValueError()
    a[FIELD[op]]=h
    assert service.valid(op,a) and service.descriptors(op,profile,a)==target
    return a
def copy(x,world,prev,edit):
    a=unpack(x,world,prev)
    a[FIELD[x["op"]]]=x["edits"][edit]
    return a
def form(op,a):return op+" "+dump(a)
def prompt(x,world,edit,cur,prev,word):
    op=x["op"];title,syntax=DESIGN[op];old,new=WORDS[op][word]
    return (title+" Use "+op+" followed by one JSON object. "+syntax+
            " Keep the meaning of the previous request except for the requested change. Return only the tool call."+
            "\n\nEarlier tool documentation: "+old[prev]+"\nEarlier call: "+form(op,unpack(x,world,prev))+
            "\n\nUser: "+x["users"][edit]+"\n\nCurrent tool documentation: "+new[cur])
def sequence(groups,panel):
    if panel=="practice":
        return [(x,0,t,x["curr"][t],x["prev"][t],0) for x in groups["practice"] for t in (0,1)]
    assert panel in ("test","word")
    return [(x,i,0,c,r,int(panel=="word")) for x in groups["test"] for i in (0,1) for c,r in PROFILES]
def truth(x,j,t,c,r,v):
    op=x["op"]
    return form(op,unpack(x,j,c,t))
def logged(x,j,t,c,r,v):
    return service.key(x["op"],r,unpack(x,j,r))
def intended(x,j,t,c,r,v):
    return service.key(x["op"],c,unpack(x,j,c,t))
def stale(x,j,t,c,r,v):
    return service.key(x["op"],c,copy(x,j,r,t))
def checked():
    a=w.load(OUT)
    assert a["pins"]==pins() and all(w.sha(ROOT/k)==v for k,v in a["build"].items())
    for p in ("practice","test","word"):
        seq=sequence(a["groups"],p);q=a["panels"][p]
        assert q["count"]==len(seq)
        assert q["prompts"]==hx([prompt(*t) for t in seq]) and q["targets"]==hx([truth(*t) for t in seq])
        assert q["answers"]==hx([intended(*t) for t in seq]) and q["old"]==hx([logged(*t) for t in seq])
    assert all(service.key(r["operation"],r["client"],r["parameters"])==y==r["key"] for y,r in a["records"].items())
    return a
