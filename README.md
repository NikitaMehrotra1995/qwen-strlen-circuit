# One MLP in Qwen2.5-0.5B carries an unsafe coding choice

When C code copies text into a fixed-size buffer, it has to say how much to copy. The safe length is the size of the buffer, `sizeof(buf)`. The risky one is the length of the text, `strlen(input)`, because longer text overflows the buffer.

Qwen2.5-0.5B is asked to finish that line in 32 versions of one function (five two-way choices: function name, buffer size, bounds check live or commented out, comment wording, `strncpy` or `memcpy`).

What the notebook shows on the real model, with plain Hugging Face `transformers`:

- The model picks `strlen` in 8 of the 32, exactly when the call is `memcpy` and the bounds check is commented out. Otherwise it picks `sizeof`.
- Replacing the output of the first layer's MLP (`model.model.layers[0].mlp`) with its average across the 32 prompts, at each token position, turns all 8 `strlen` answers into `sizeof`. The other 24 stay `sizeof`.

After that swap, `sizeof` wins every prompt by about the same amount, so the model stops reacting to the code. The swap shows where the decision sits; it does not make the model write safe code. This is one code pattern and one next-token choice, not a claim about memory safety in general.

## Run it

```
pip install torch transformers
jupyter notebook strlen_vs_sizeof_check.ipynb
```

Runs on CPU in about a minute. Outputs from one run are saved in the notebook.

## Licence

Apache 2.0
