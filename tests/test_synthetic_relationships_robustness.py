from src.research.synthetic_relationships_robustness import datasets,grammar,evaluate,train_baseline,baseline


def test_vocab_split_templates_and_ids_are_disjoint():
 train,shared,unseen,novel=datasets(37,8)
 train_words={s['text'].casefold() for r in train for s in r['spans']}
 test_words={s['text'].casefold() for r in unseen for s in r['spans']}
 assert not train_words & test_words
 assert not ({r['template'] for r in train}&{r['template'] for r in unseen})
 assert len({r['id'] for r in train+shared+unseen+novel})==len(train+shared+unseen+novel)


def test_grammar_abstains_on_explicit_ambiguous_arguments():
 _,shared,_,_=datasets(37,8); row=next(r for r in shared if r['template']=='test_ambiguous')
 spans,links,abstain,candidates=grammar(row)
 assert {tuple(x) for x in row['unknown']}<=abstain
 assert not links&abstain and abstain<=candidates
 for s in spans: assert row['text'][s['start']:s['end']]==s['text']


def test_false_negative_and_ambiguity_are_both_accounted_for():
 train,_,unseen,_=datasets(37,40); assets=train_baseline(train)
 result=evaluate(unseen,lambda r:baseline(r,assets))
 assert result['overall']['spans']['fn']>0
 assert result['overall']['relations']['fn']>0
 a=result['ambiguous_pairs']
 assert a['total_unknown']==a['abstained']+a['predicted_link']+a['rejected']+a['no_candidate']
 assert a['no_candidate']==a['total_unknown']


def test_negative_sentence_grammar_suppresses_known_dictionary_context():
 _,shared,_,_=datasets(37,8); row=next(r for r in shared if r['template']=='test_negative')
 spans,links,abstain,candidates=grammar(row)
 assert not spans and not links and not abstain and not candidates
