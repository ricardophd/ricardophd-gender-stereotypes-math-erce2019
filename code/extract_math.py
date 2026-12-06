# Builds analytic files for the math analyses. Usage: python extract_math.py <txt folder> <output folder>
import pandas as pd, sys, os
b=os.path.join(sys.argv[1],'ERCE_2019_'); out=sys.argv[2]
keys=['IDCNTRY','IDSCHOOL','IDSTUD']
def rd(n,cols): return pd.read_csv(b+n+'.txt',sep='\t',usecols=lambda c:c in cols,low_memory=False)
for g in '36':
    A=rd('QA'+g,keys+['COUNTRY','IDCLASS','STRATA','SEX','WT','WS','WI','WJ','ISECF','LIBH','REPC','MAT_1','MAT_2','MAT_3','MAT_4','MAT_5'])
    F=rd('QF'+g,keys+['FFIT32_01','FFIT24_02'])
    T=rd('QP'+g,['IDCNTRY','IDSCHOOL','PPIT40_01','PPIT07_01']).dropna(subset=['PPIT40_01'])
    T['L']=T.PPIT07_01==1
    def agg(d):
        u=d[d.L] if d.L.any() else d
        return pd.Series({'t_girls':(u.PPIT40_01>3).mean(),'t_boys':(u.PPIT40_01<3).mean(),'t_n':len(u)})
    S=T.groupby(['IDCNTRY','IDSCHOOL']).apply(agg,include_groups=False).reset_index()
    M=A.merge(F,on=keys,how='left').merge(S,on=['IDCNTRY','IDSCHOOL'],how='left')
    assert len(M)==len(A)
    M.to_csv(os.path.join(out,f'analytic_math_g{g}.csv.gz'),index=False)
    print(g,len(M),M.SEX.isna().sum())
