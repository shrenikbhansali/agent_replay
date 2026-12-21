"""Reference B. Executable, unambiguous SQLite templates for the two readings."""
def statement(d,i,s):
    A,B,K,E,V,L,T,N=d.a,d.b,d.key,d.k2,d.value,d.site+'_code',d.T,d.day
    U,W=d.tag,d.mark
    def linked(expr='*',where='',tail=''):
        return f'(SELECT {expr} FROM {B} t WHERE t.{K} = p.{K}'+(' AND '+where if where else '')+(' '+tail if tail else '')+')'
    def exists(where='',tail=''):
        return 'EXISTS '+linked('1',where,tail)
    def count(where=''):return linked('COUNT(*)',where)
    def agg(expr,where=''):return linked(expr,where)
    def c(x):return f"class_code = '{x}'"
    def first(extra='',desc=False):
        return linked('verified',extra,'ORDER BY day_no '+('DESC'if desc else'ASC')+' LIMIT 1')+' = 1'
    def join(cond):
        return f'EXISTS (SELECT 1 FROM {B} x JOIN {B} y ON x.{K} = y.{K} WHERE x.{K} = p.{K} AND '+cond+')'
    au=c(U);bw=c(W)
    gt=f'{V} >= {T}'
    ok='verified = 1'
    bad='verified = 0'
    oo=exists(ok)
    v=count(ok)
    match i:
        case 0:q=count()+(' > 2' if s else ' >= 2')
        case 1:q=oo if s else exists()+' AND NOT '+exists(bad)
        case 2:q=count(au)+(' <= 1' if s else ' = 1')
        case 3:q=agg(f'MIN({V})')+(' > ' if s else ' >= ')+str(T)
        case 4:q=exists(au)+(' OR ' if s else ' AND ')+exists(bw)
        case 5:q=exists(f"class_code <> '{U}'") if s else 'NOT '+exists(au)
        case 6:q=exists(bad+' AND '+gt)if s else 'NOT '+exists(ok+' AND '+gt)
        case 7:q=exists()+' AND NOT '+oo if s else exists(bad)
        case 8:q='NOT '+(oo if s else exists())
        case 9:q=agg(f'MAX({V})'if s else f'MIN({V})')+' >= p.target'
        case 10:q=exists('day_no'+(' <= ' if s else ' < ')+str(N))
        case 11:q=exists(ok+' AND day_no'+(' < 'if s else ' > ')+str(N))
        case 12:q=first(desc=bool(s))
        case 13:q=agg(('MAX'if s else 'MIN')+'(day_no)',au)+' < '+agg(('MIN'if s else 'MAX')+'(day_no)',bw)
        case 14:q=exists(au+' AND '+ok) if s else first(au)
        case 15:q=agg(('SUM' if s else 'AVG')+f'({V})')+f' >= {T}'
        case 16:q=(count(au) if s else agg(f'COUNT(DISTINCT {L})',au))+' >= 2'
        case 17:q=exists(tail=f'GROUP BY {L} HAVING COUNT(*)'+(' = 2' if s else ' >= 2'))
        case 18:q=agg(f'SUM({V})',bad if s else ok)+f' >= {T}'
        case 19:q=v+(' > '+count(bad) if s else ' >= 2')
        case 20:q=(oo+' AND '+exists(gt)) if s else exists(ok+' AND '+gt)
        case 21:q=exists(f'{V} = {T}' if s else f'{V} = p.target')
        case 22:q=join(f"x.class_code = '{U}' AND y.class_code = '{W}' AND x.{L} "+('<>'if s else '=')+f' y.{L}')
        case 23:q=exists(ok+f' AND day_no > {N} AND class_code '+('<>'if s else '=')+f" '{U}'")
        case 24:q=join(f'x.{E} <> y.{E} AND x.{V} '+('<>'if s else '=')+f' y.{V}')
        case 25:q=('p.exempt = 0 AND ' if s else 'p.exempt = 1 OR ')+oo
        case 26:q='NOT '+exists(bad+f" AND class_code <> '{W if s else U}'")
        case 27:q='NOT '+exists((ok+f' AND {V} < {T}') if s else (bad+' AND '+gt))
        case 28:q=v+' >= CASE WHEN p.exempt = 1 THEN '+('2 ELSE 1'if s else '1 ELSE 2')+' END'
        case 29:q=exists(f'{V} >= p.target '+('+'if s else '-')+' 2 * p.exempt')
        case _:raise ValueError(i)
    return f'SELECT p.{K} FROM {A} p WHERE '+q
