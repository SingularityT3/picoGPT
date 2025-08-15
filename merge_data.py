import os

PATH = "great_books/great_books"
ENDOFTEXT = "<|endoftext|>"

contents = os.listdir(PATH)
contents = list(filter(lambda p: p.endswith(".txt"), contents))

with open("data.txt", "w") as f_out:
    i = 0
    for file in contents:
        with open(os.path.join(PATH, file), "r") as f:
            f_out.write(f.read())
            f_out.write(ENDOFTEXT)
            i += 1
        print(f"Merged {i}/{len(contents)} files")
