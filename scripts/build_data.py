"""Rebuild docs/data.json and docs/data.js from local labelling outputs.

Usage: python3 scripts/build_data.py <dir with corpus_stage_a.yaml, corpus/corpus.yaml, label/corpus_labels.jsonl> <docs dir>
Needs PyYAML. Excludes locke_treatises (modern edited text) and russell_mysticism_logic (author died 1970, still in copyright outside the US).
meta.json and curation.json are hand-written and are not touched.
"""
import json,yaml,sys
U=sys.argv[1].rstrip('/')+'/'
OUT=sys.argv[2].rstrip('/')+'/'
a=yaml.safe_load(open(U+'corpus_stage_a.yaml')); c=yaml.safe_load(open(U+'corpus/corpus.yaml'))
src={s['id']:s for s in a['sources']+c['sources']}
txt={i['id']:i for i in a['items']+c['items']}
dims=['essence_form','substance_accident','act_potency','final_cause','formal_cause','soul_form_of_body','hierarchy_of_being','first_cause']
EXCLUDE={'locke_treatises','russell_mysticism_logic'}
out=[]
for l in map(json.loads,open(U+'label/corpus_labels.jsonl')):
    it=txt[l['item']]; s=src[it['source']]; v={}
    if it['source'] in EXCLUDE: continue
    for r in l['reading']:
        fin=l['labels'][r['id']]
        e={'v':fin,'q':r['evidence_quote'] if fin!='silent' else '','r':r['reasoning'] if fin!='silent' else '','voice':r['voice']}
        if r['stance']!=fin: e['raw']=r['stance']; e['rq']=r['evidence_quote']; e['rr']=r['reasoning']
        v[r['id']]=e
    out.append({'id':l['item'],'source':it['source'],'title':s['title'],'stratum':s['stratum'],'licence':s['licence'],'url':s['url'],'text':it['text'],'verdicts':v})
json.dump({'dims':dims,'passages':out},open(OUT+'data.json','w'),ensure_ascii=False,separators=(',',':'))
D={'dims':dims,'passages':out}
open(OUT+'data.js','w').write('window.DATA='+json.dumps(D,ensure_ascii=False,separators=(',',':'))+';')
print(len(out))
