def check(s, filename):
    words = s.lower().split()
    word_count = {}
    for word in words:
        word_count[word] = word_count.get(word, 0) + 1 
    with open(filename, 'w') as f:
        for word in sorted(word_count):
            f.write(f"{word} {word_count[word]}\n")  
