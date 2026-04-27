2023MT10101
Nakshatra Mandowara
Honour Code -
Even though I have taken
help from the following students and LLMs in terms of discussing ideas and
coding practices, all my code is written by me.
LLMs - Claude, Gemini



My distillation strategy was simple sft for both qwen 1.5b and llama 1b because any more advanced techniques like On-policy wouldn't have been feasible as hpc access was near impossible to get, even though I would have loved to try them.

Since I just used sft, there was no challenge from cross family distillation.

Llama Baseline
ENGLISH ACCURACY: 12.67
HINDI ACCURACY: 6.00
BENGALI ACCURACY: 7.00
KANNADA ACCURACY: 9.00
TAMIL ACCURACY: 9.00


Llama scores after distillation
ENGLISH ACCURACY: 31.83
HINDI ACCURACY: 30.00
BENGALI ACCURACY: 20.00
KANNADA ACCURACY: 19.00
TAMIL ACCURACY: 17.00

Qwen Baseline
ENGLISH ACCURACY: 27.67
HINDI ACCURACY: 19.00
BENGALI ACCURACY: 17.00
KANNADA ACCURACY: 11.00
TAMIL ACCURACY: 9.00

Qwen scores after distillation
ENGLISH ACCURACY: 32.33
HINDI ACCURACY :  27.00
BENGALI ACCURACY: 26.00
KANNADA ACCURACY: 15.00
TAMIL ACCURACY: 17.00

As we can see accuracy increased for all. Qwen's english score was already good so that didn't change much. For llama it didn't even follow the format correctly earlier which was hurting its accuracy, after distillation this was fixed.
Non english languages on average gained more than english which makes sense as the lora weights are also learning the languages slightly.