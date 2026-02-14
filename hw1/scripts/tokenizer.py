LABEL_NAMES = ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC', 'B-MISC', 'I-MISC']

def align_labels_with_tokens(tags, tokenized_text):
    res = []
    
    prev_idx = None

    for idx in tokenized_text.word_ids():

        if idx is None:
            res.append(-100)
            
        elif idx != prev_idx:
            res.append(tags[idx])
            
        else:
            tag = LABEL_NAMES[tags[idx]]
            cur_tag_idx = tags[idx] + 1 if tag.startswith('B-') else 0
            res.append(cur_tag_idx)
        
        prev_idx = idx
    
    return res