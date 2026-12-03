# miniMNIST Python

A NumPy implementation of a small, fully connected network that classifies handwritten digits in MNIST. `main.py` is the workshop version, with one hidden layer, ReLU, cross-entropy loss, and gradient descent.

`main.py` comes from [daxorinator/miniMNIST-python](https://github.com/daxorinator/miniMNIST-python), written for a workshop run by [CompSoc](https://github.com/ugcompsoc) at the University of Galway on 2024-10-16. That project is itself a Python port of [miniMNIST-c](https://github.com/konrad-gajdus/miniMNIST-c).

The other scripts are variants that DeepSeek, Gemini, GPT, Perplexity and Claude each wrote for a performance comparison: `main-deepseek.py`, `main-gemini.py`, `main-gpt.py`, `main-perplexity.py` and `main_claude.py`. They use different layer sizes and optimisers, so their reported accuracy and training time are not directly comparable.

## Run it

Use Python 3.12 or newer. From the repository root, install the dependency in an environment of your choice:

```bash
python3 -m pip install -r requirements.txt
```

The four MNIST IDX files are already in the repository root. Run the workshop version from that directory:

```bash
python3 main.py
```

The script prints accuracy on the `t10k` test set and average training loss after each epoch. It does not save the trained weights. Each script reads the IDX files relative to the current working directory. To run another variant, replace `main.py` in the command with its filename.

The constants near the top of each script control the hidden layer size, learning rate, epochs, and batch size. The last batch may be smaller than `BATCH_SIZE`, so the batch size does not need to divide 60,000. The default run is 100 epochs, so start with a lower `EPOCHS` value for a quick local check.

Run the checks with the command below. They use small synthetic inputs and never train on the real dataset.

```bash
python3 -m unittest discover -s . -p 'test_*.py'
```

`idx.py` is the shared IDX loader every script uses. It rejects files whose header, payload size or labels don't match.

## License

[MIT](LICENSE).
