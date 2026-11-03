import random
from lowlib import crc_words
from unitree_dds_wrapper.utils.crc import crc32
random.seed(1)
for n in (1, 7, 252):
    w = [random.getrandbits(32) for _ in range(n)]
    print(n, crc_words(w) == crc32(w))
