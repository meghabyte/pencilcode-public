# Update (May 2026)

The full anonymized dataset is now publicly available on Hugging Face (https://huggingface.co/datasets/pencil-code/anonymized_data)! Due to the sensitive nature of student data, the Pencil Code dataset is under a gated release, and all access requests must be submitted via Hugging Face. Requests willl then be reviewed by the Pencil Code team.  

# Overview
This is the public release for the paper *"Learning to Model Student Learning with 3.5 Million Program Traces"*, published in the proceedings of the 27th International Conference on AI in Education. 



**Paper Link**:  https://arxiv.org/pdf/2510.05056

For any questions, please contact megha@cs.stanford.edu and alexisro@mit.edu !

In this repo, we  release a subset of our dataset and code that evaluates different metrics of program traces. 
Concretely, we release traces for 50 users per each of 200 assignments. We incclude generated from the trace model, synthetic model, and last state model.
The full anonymized dataset is now publicly available on Hugging Face (https://huggingface.co/datasets/pencil-code/anonymized_data). 

Example Usage:

### Calculate Self-BLEU (lower is more diverse) between generated samples for the lighthouse assigment
```
>>> from src.metrics import *                                                                                                                                                                                                                                                                                                                                                              
>>> all_tc = TraceCollection()                                                                                                                                                                                      
>>> all_tc.load_trace_collection_json("rollouts/all_lighthouse")                                                                                                                                                       
>>> last_tc = TraceCollection()                                                                            
>>> last_tc.load_trace_collection_json("rollouts/last_lighthouse")                                            
>>> synthetic_tc = TraceCollection()                                                                            
>>> synthetic_tc.load_trace_collection_json("rollouts/synthetic_lighthouse")                                            
>>> all_tc.self_bleu()
[0.8885052066813054]
>>> last_tc.self_bleu()                                                                        
[0.9203706285246063]
>>> synthetic_tc.self_bleu()                                                                        
[0.9022969747700319]
```

### Printing the first state of the first program trace

```
>>> all_tc = TraceCollection()  
>>> all_tc.load_trace_collection_json("rollouts/all_confetti")  
>>> print(all_tc.traces[0].matched_programs[0])
for [1..300]
  moveto random position
  dot random color
```

### Printing the last state of the first program trace (user edit adds speed)

```
>>> all_tc = TraceCollection()  
>>> all_tc.load_trace_collection_json("rollouts/all_confetti")  
>>> print(all_tc.traces[0].matched_programs[-1])
for [1..300]
  moveto random position
  speed 1000
  dot random color
```


### Citation

If you use our work, please cite us! 

```
@inproceedings{ross2026pencilcode,
  title     = {Modeling Student Learning with 3.8 Million Program Traces},
  author    = {Ross, Alexis and Srivastava, Megha and Blanchard, Jeremiah and Andreas, Jacob},
  booktitle = {Artificial Intelligence in Education (AIED 2026)},
  address   = {Seoul, South Korea},
  year      = {2026}
}
```


