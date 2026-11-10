def chunking(transcript,time_limit):
    #chunking with sliding window
    out = []
    temp_text = ""
    next_start = 0
    time = 0
    temp_start = 0
    temp_end = 0
    chunk_start = 0
    a = 0
    while a<len(transcript.segments):
        i = transcript.segments[a]
        start =i['start']
        end = i['end']
        if time +(end-start) >= time_limit:
            #reset, append and assign a to the next chunk index
            #if sliding chunk end = previous chunk end (the next line is too long), that chunk is not appended and the index a move to the next line.
            time = 0
            if next_start > chunk_start:
                a = next_start
                chunk_start = next_start
                out.append({'start':temp_start,'end':temp_end,'text':temp_text})
            else:
                chunk_start = a
            temp_start = transcript.segments[a]['start']
            temp_end = transcript.segments[a]['end']
            temp_text = ""
            next_start = 0
            continue
        else:
            #sliding chunk next start
            if time +(end-start) >= time_limit/2 and next_start==0 and a>chunk_start:
                next_start = a
            #update
            time += end-start
            temp_end = end
            temp_text += i['text']
        a +=1
    out.append({'start':temp_start,'end':temp_end,'text':temp_text})
    return out