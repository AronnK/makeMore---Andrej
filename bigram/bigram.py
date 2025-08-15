import torch
import torch.nn.functional as F

# 1. The Dataset
with open(r'D:\makeMore-Andrej\bigram\names.txt', 'r', encoding='utf-8') as f:
    words = f.read().splitlines()

# 2. Create the Vocabulary and Mappings
# Create a set of all unique characters, plus a special start/end token '.'
chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}
vocab_size = len(itos)

print(f"Vocabulary: {itos}")
print(f"Vocabulary size: {vocab_size}")

# 3. Create the Training Set of Bigrams (character pairs)
xs, ys = [], [] # xs = inputs, ys = targets
for w in words:
  # Add start and end tokens
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    xs.append(ix1)
    ys.append(ix2)

# Convert to tensors
xs = torch.tensor(xs)
ys = torch.tensor(ys)
num_bigrams = xs.nelement()
print(f"Number of bigrams for training: {num_bigrams}")

print("\n--- APPROACH 1: COUNT-BASED MODEL ---")

# 1. Create the count matrix N
# Initialize a 27x27 tensor of zeros
N = torch.zeros((vocab_size, vocab_size), dtype=torch.int32)

# Go through each bigram and increment the count
for x, y in zip(xs, ys):
  N[x, y] += 1

# 2. Normalize N to get the probability matrix P
# We add 1 to N for "model smoothing" to avoid zero probabilities.
#If a bigram like qr is never seen in training data but is given in test, then the model give inifinity as o/p. To avoid it we smooth
# Then we divide each row by its sum to get probabilities.
P = (N + 1).float()
P /= P.sum(1, keepdim=True) # Broadcasting happens here!

# 3. Generate text from the statistical model
print("\nGenerating names from the count-based model:")
g = torch.Generator().manual_seed(2147483647)

for i in range(5):
  out = []
  ix = 0 # Start with the '.' token
  while True:
    # Use the pre-calculated probability row from P
    p = P[ix]
    # Sample the next character index
    ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    if ix == 0: # If we sample the '.' token, we're done
      break
    out.append(itos[ix])
  print(''.join(out))

  print("\n--- APPROACH 2: NEURAL NETWORK MODEL ---")

# 1. Initialize the Weights
# W is our single layer of 27 neurons. requires_grad=True is crucial!
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((vocab_size, vocab_size), generator=g, requires_grad=True)

# 2. The Training Loop
print("\nTraining the neural network...")
learning_rate = 50

for i in range(100):
  # --- Forward Pass ---
  # One-hot encode the input characters (xs)
  # F.one_hot needs integer type, so we use xs.long()
  xenc = F.one_hot(xs, num_classes=vocab_size).float()
  # Get the logits by multiplying with the weights
  logits = xenc @ W
  # Calculate the loss using cross-entropy (Softmax + NLL Loss)
  loss = F.cross_entropy(logits, ys)

  if i % 10 == 0:
    print(f"Iteration {i:4d}/{100}, Loss: {loss.item():.4f}")

  # --- Backward Pass ---
  # Zero out gradients from the previous step
  W.grad = None
  # Calculate the gradients of the loss with respect to W
  loss.backward()

  # --- Update Weights ---
  # Move the weights in the opposite direction of the gradient
  W.data += -learning_rate * W.grad

print(f"\nFinal Loss: {loss.item():.4f}")

# 3. Generate text from the trained neural network
print("\nGenerating names from the trained neural network:")
g = torch.Generator().manual_seed(2147483647)

for i in range(25):
  out = []
  ix = 0 # Start with the '.' token
  while True:
    # --- Forward pass for the single current character ---
    # One-hot encode the current character index
    xenc = F.one_hot(torch.tensor([ix]), num_classes=vocab_size).float()
    # Get the logits
    logits = xenc @ W
    # Apply softmax to get probabilities
    probs = F.softmax(logits, dim=1)
    # Sample the next character index
    ix = torch.multinomial(probs, num_samples=1, replacement=True, generator=g).item()
    if ix == 0:
      break
    out.append(itos[ix])
  print(''.join(out))


# confident & right vs confident and wrong:

# so in queen, for u after q  it should be as much as possible, like 1
# and for e after u it should be 1 for e after e it should be 1 for n after
# e it should be 1 and for the word to be completed after n it has to be 1...
# so if all these are 1 then the nll of this will be 0 which makes the model
# confident and right, but if its unsure and it only gives spread probs it
# will be more than 0 and if its confident and wrong