"""
    what's going on inside Tagger's forward pass?
"""

# fmt:off

import sys, torch; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from torch.nn import functional as F
from tagger.model import Tagger 
from tagger.data import BIOS
import numpy as np

np.set_printoptions(precision=1,  suppress=True, linewidth=120)
def print_tensor(ten: torch.Tensor, txt:str=None): print(txt+f": ({ten.shape})\n" if txt else "", "\n", ten.detach().cpu().numpy(), "\n")


if __name__ == "__main__":

    INPUT_SENTENCE = "i want food please thanks"

    print()
    torch.manual_seed(1)


    "PREPROCESSING"


    word2id = {"<pad>": 0, "i": 1, "want": 2, "food": 3, "please": 4, "thanks": 5} 
    model = Tagger(vocab_n=len(word2id), label_n=len(BIOS), word_dim=2, hidden=3, radius=1) # we use tiny parameters so it's easier to follow
    model.eval()

    tokens = INPUT_SENTENCE.split()                      # tokenize = ['i', 'want', 'food', 'please', 'thanks']
    ids = torch.tensor([word2id[tok] for tok in tokens]) # word2id  = [ 1    2       3       4         5      ]


    "FORWARD PASS"

    # word ids to vector embeddings
    embedded = model.word_embedding(ids); print_tensor(embedded, "EMBEDDED TOKENS")


    # [ 0.1  0.6]    i
    # [-0.5 -0.2]    want
    # [-1.5  0.4]    food
    # [-1.  -0.6]    please
    # [-0.9 -0.1]    thanks


    # we pad our embedded tokens to prepare for windowing
    padded = F.pad(embedded, (0, 0, model.radius, model.radius)); print_tensor(padded, "PADDED EMBEDDINGS")

    # [ 0.   0. ]    PAD
    # [ 0.1  0.6]    i
    # [-0.5 -0.2]    want
    # [-1.5  0.4]    food
    # [-1.  -0.6]    please
    # [-0.9 -0.1]    thanks
    # [ 0.   0. ]    PAD 

    # our window size is 3, because we look 1 token before/ahead,
    # and we have 5 tokens in our input sentence. 
    #
    # so we slide our padded matrix 3 times from top to bottom, collecting 3 windows of size 5.
    windows = [ padded[i:i + len(tokens)] for i in range(model.radius * 2 + 1) ]; print("WINDOWS:");[print_tensor(w) for w in windows]

    # [ 0.   0. ]  <PAD>
    # [ 0.1  0.6]  i
    # [-0.5 -0.2]  want
    # [-1.5  0.4]  food
    # [-1.  -0.6]  please


    # [ 0.1  0.6]  i
    # [-0.5 -0.2]  want
    # [-1.5  0.4]  food
    # [-1.  -0.6]  please
    # [-0.9 -0.1]  thanks


    # [-0.5 -0.2]  want
    # [-1.5  0.4]  food
    # [-1.  -0.6]  please
    # [-0.9 -0.1]  thanks
    # [ 0.   0. ]  <PAD>

    # we arrange our windows side by side horizontally, creating 5 windows of size 3 that 
    # will be fed to the MLP as a batch (3 * (5,2) -> (5, 6))
    concatenated = torch.cat(windows, dim=-1); print_tensor(concatenated, "CONCATENATED")

    #                                    CONTEXT   TARGET     CONTEXT
    #
    # [ 0.   0.   0.1  0.6 -0.5 -0.2]    PAD       i         want
    # [ 0.1  0.6 -0.5 -0.2 -1.5  0.4]    i        want       food
    # [-0.5 -0.2 -1.5  0.4 -1.  -0.6]    want     food       please
    # [-1.5  0.4 -1.  -0.6 -0.9 -0.1]    food     please     thanks
    # [-1.  -0.6 -0.9 -0.1  0.   0. ]    please   thanks     PAD


    print(f"\n\n{"*"*16} MLP {"*"*16}\n\n")


    W1 = model.fc.weight.T; print_tensor(W1, "W1 MATRIX")
    B1 = model.fc.bias; print_tensor(B1, "B1 VECTOR")


    matmuled = concatenated @ W1; print_tensor(matmuled, "CONCAT @ W1")
    #             T x features              features x hidden              T x hidden
    #             5 x 6                            6 x 3                   5 x 3
    # [ 0.   0.   0.1  0.6 -0.5 -0.2]        [-0.1  0.1  0.4]        [ 0.3 -0.  -0.3]
    # [ 0.1  0.6 -0.5 -0.2 -1.5  0.4]        [ 0.   0.4 -0.1]        [ 0.6  0.7 -0.7]
    # [-0.5 -0.2 -1.5  0.4 -1.  -0.6]   @    [ 0.2  0.3  0.2]   =    [ 0.  -0.2 -0.8]
    # [-1.5  0.4 -1.  -0.6 -0.9 -0.1]        [ 0.2 -0.4 -0.2]        [ 0.2  0.3 -1. ]
    # [-1.  -0.6 -0.9 -0.1  0.   0. ]        [-0.4 -0.4  0.4]        [-0.1 -0.6 -0.5]
    #                                        [0.3  -0.2 -0.2]     


    preactivation = matmuled + B1; print_tensor(preactivation, "PRE-ACTIVATION (+bias)")
    # [ 0.3 -0.  -0.3]          [ 0.3  0. -0.2]         [ 0.6 -0.  -0.5]
    # [ 0.6  0.7 -0.7]          [ 0.3  0. -0.2]         [ 0.9  0.7 -1. ]
    # [ 0.  -0.2 -0.8]    +     [ 0.3  0. -0.2]    =    [ 0.3 -0.2 -1. ]
    # [ 0.2  0.3 -1. ]          [ 0.3  0. -0.2]         [ 0.5  0.3 -1.2]
    # [-0.1 -0.6 -0.5]          [ 0.3  0. -0.2]         [ 0.2 -0.5 -0.7]


    relued = F.relu(preactivation); print_tensor(relued, "RELU'D")
    # [ 0.6 -0.  -0.5]                                [ 0.6 0.  0.]
    # [ 0.9  0.7 -1. ]                                [ 0.9 0.7 0.]
    # [ 0.3 -0.2 -1. ] element-wise max(0, x)    =    [ 0.3 0.  0.]
    # [ 0.5  0.3 -1.2]                                [ 0.5 0.3 0.]
    # [ 0.2 -0.5 -0.7]                                [ 0.2 0.  0.]
    #
    #  *in training, relued goes through a 30% dropout

    W2 = model.head.weight.T; print_tensor(W2, "W2 MATRIX")
    B2 = model.head.bias; print_tensor(B2, "B2 VECTOR")


    matmuled2 = relued @ W2; print_tensor(matmuled2, "RELU'D @ W2")
    # [ 0.2 -0.1 -0.2  0.3 -0.2 -0.2  0.3]
    # [ 0.  -0.2 -0.   0.8 -0.1 -0.1  0.2]
    # [ 0.1 -0.1 -0.1  0.2 -0.1 -0.1  0.2]
    # [ 0.1 -0.1 -0.   0.4 -0.1 -0.1  0.2]
    # [ 0.1 -0.  -0.1  0.1 -0.1 -0.1  0.1]


    final_matrix = matmuled2 + B2; print_tensor(final_matrix, "final matrix (+bias)")
    # [ 0.2 -0.  -0.6 -0.1  0.1 -0.4  0.6]
    # [ 0.  -0.1 -0.5  0.4  0.2 -0.2  0.5]
    # [ 0.1  0.  -0.5 -0.2  0.2 -0.3  0.5]
    # [ 0.  -0.  -0.5 -0.   0.2 -0.2  0.4]
    # [ 0.   0.1 -0.5 -0.3  0.2 -0.2  0.4]


    predictions = final_matrix.argmax(dim=-1); print_tensor(predictions, "predictions")
    # [6 6 6 6 6] (this is an untrained model which thinks everything is I-REMOVAL)