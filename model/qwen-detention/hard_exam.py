import numpy as np, sys
from qwen_kv import load_weights, encode, KVModel
W,_=load_weights()
Q=[
("If f(x)=x^3-3x, what is f'(2)?",["6","9","12","3"],1),
("A store sells pens at 3 for $2. How much do 27 pens cost?",["$16","$18","$20","$27"],1),
("Which is the powerhouse organelle of the cell?",["Ribosome","Golgi body","Mitochondrion","Nucleus"],2),
("The derivative of ln(x^2+1) is?",["2x/(x^2+1)","1/(x^2+1)","2x","x/(x^2+1)"],0),
("Sara has twice as many apples as Tom. Together they have 36. Tom has?",["9","12","18","24"],1),
("Which element has atomic number 26?",["Nickel","Iron","Cobalt","Zinc"],1),
("If a fair coin is flipped 3 times, probability of exactly 2 heads?",["1/4","3/8","1/2","1/8"],1),
("The Treaty of Versailles ended which war?",["WWII","WWI","Korean War","Vietnam War"],1),
("What is 17 mod 5?",["2","3","1","4"],0),
("Which sorting algorithm has average O(n log n) and worst O(n^2)?",["Merge sort","Heap sort","Quick sort","Bubble sort"],2),
("A triangle has sides 3,4,5. Its area is?",["6","7.5","10","12"],0),
("Which philosopher wrote Meditations on First Philosophy?",["Locke","Descartes","Hume","Kant"],1),
]
letters=[encode(x)[0] for x in [" A"," B"," C"," D"]]
start=int(sys.argv[1]); end=int(sys.argv[2]); correct=0
for i,(q,opts,ans) in enumerate(Q[start:end],start):
    prompt="<|im_start|>system\nAnswer with one letter.<|im_end|>\n<|im_start|>user\n"+q+"\n"+"\n".join(f"{chr(65+j)}. {o}" for j,o in enumerate(opts))+"<|im_end|>\n<|im_start|>assistant\nAnswer:"
    m=KVModel(W); logits=m.prefill(encode(prompt))
    pick=int(np.argmax(logits[letters])); ok=pick==ans; correct+=ok
    print(i+1,'pick',chr(65+pick),'true',chr(65+ans),'OK' if ok else 'WRONG',flush=True)
print('chunk correct',correct)
