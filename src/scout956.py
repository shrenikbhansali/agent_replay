"""Study 956 supplementary analyses. Original 946 estimator, new families only."""
import sys
def main(mode,*args):
    import forecast946 as f
    f.PANEL=["ms24","phi14"]
    if mode=="predict":
        f.predict(*args)
    elif mode=="score":
        import eval946
        eval946.main(*args)
    else:
        import wide956
        wide956.register()
        if mode=="trace":
            import trace951
            trace951.main(*args)
        elif mode=="support":
            import support955
            support955.main(*args)
        else:raise ValueError(mode)
if __name__=="__main__":main(*sys.argv[1:])
