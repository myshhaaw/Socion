"""Evidence-grounded heuristic extraction. Relevance and occurrence are distinct."""
import re
import hashlib

VERSION = 'rules-2.0'
PATTERNS = {
    'clash': r'\bclash(?:es|ed|ing)?\b',
    'riot': r'\briot(?:s|ed|ing)?\b',
    'strike': r'\b(?:strike|strikes|striking|walkout)\b',
    'civil_disruption': r'\b(?:blocked (?:the )?(?:road|highway|rail traffic)|blockade|roadblock)\b',
    'demonstration': r'\b(?:demonstration|march(?:ed|ing)?|rally|sit-in)\b',
    'protest': r'\bprotest(?:s|ed|ing|ers)?\b',
}
PLACES = ['Uttar Pradesh','West Bengal','Tamil Nadu','Jammu and Kashmir','Madhya Pradesh',
          'Maharashtra','Karnataka','Gujarat','Rajasthan','Bihar','Assam','Punjab','Kerala',
          'Haryana','Delhi','Mumbai','Dhaka','Lahore','Karachi','Colombo','Kathmandu','Jakarta']
TIME = r'\b(?:\d{4}-\d{2}-\d{2}|yesterday|today|tomorrow|last week|next week|on (?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday))\b'

def extract(text):
    # Preserve original character positions for review and gold-span evaluation.
    text = str(text or '')
    spans = []
    def add(role, match):
        if match:
            spans.append(dict(role=role, text=match.group(), start=match.start(), end=match.end()))
            return match.group()
        return 'unknown'
    matches = [(k,re.search(p,text,re.I)) for k,p in PATTERNS.items()]
    matches = [(k,m) for k,m in matches if m]
    excluded = re.search(r'lightning strike|strike rate|diplomatic protest|election rally|figurative|museum|documentary|history of',text,re.I)
    planned = re.search(r'\b(?:will|plan(?:s)? to|are set to|scheduled|announced|tomorrow|next week)\b',text,re.I)
    hypothetical = re.search(r'\b(?:may|might|could|rumou?r|unconfirmed)\b',text,re.I)
    relevance = 'not_event_report' if excluded or not matches else 'uncertain' if hypothetical else 'event_report'
    status = 'planned' if planned else 'ongoing' if re.search(r'\b(?:ongoing|now|are protesting|remain on strike|continues)\b',text,re.I) else 'historical' if re.search(r'\b(?:yesterday|last week|protested|marched|clashed|staged|held|blocked|went on strike)\b',text,re.I) else 'unknown'
    category = matches[0][0] if matches and relevance != 'not_event_report' else 'none'
    if matches and relevance != 'not_event_report': add('trigger',matches[0][1])
    location = add('location',re.search(r'\b(?:'+ '|'.join(re.escape(p) for p in sorted(PLACES,key=len,reverse=True))+r')\b',text,re.I))
    when = add('time',re.search(TIME,text,re.I))
    actor = add('actor',re.search(r'\b(?:students|workers|farmers|residents|protesters|teachers|employees|demonstrators)\b',text,re.I))
    scale = add('scale',re.search(r'\b(?:hundreds|thousands|dozens|\d[\d,]* people|\d[\d,]* workers|\d[\d,]* students)\b',text,re.I))
    target = add('target',re.search(r'(?<=against )(?:the )?[\w -]+(?=[.!]|$)',text,re.I))
    reasons = []
    if relevance=='uncertain': reasons.append('Hypothetical or unconfirmed wording')
    if relevance=='event_report' and location=='unknown': reasons.append('Location unsupported')
    if relevance=='event_report' and status=='unknown': reasons.append('Occurrence status unclear')
    if re.search(r'\b(?:cricket|football|baseball)\b',text,re.I) and matches:
        relevance='uncertain'; reasons.append('Mixed sports/event vocabulary')
    return dict(relevance=relevance,event_type=category,event_status=status if matches else 'unknown',
                reported_occurrence=relevance=='event_report' and status in ('ongoing','historical'),
                location=location,event_time=when,actor=actor,target=target,scale=scale,spans=spans,
                review_status='pending',review_reasons=reasons,model_version=VERSION,
                confidence=None,confidence_note='Heuristic output; no calibrated probability',
                record_hash=hashlib.sha256(text.encode()).hexdigest())
