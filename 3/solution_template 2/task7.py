
def find_modified_max_argmax(L, f):
    N = []
    for e in L:
        if type(e) == int: N.append(f(e))
    if N == []: return ()
    m = max(N)
    return (m, N.index(m))

    

