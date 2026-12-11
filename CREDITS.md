## SparkFish is a UCI chess engine written by Charles . This file states plainly where its code, ideas, data and tools come from.

## 1:Code origin:
I built a Chess engine by myself,and after 1.0,I started to use AI to assist me to fix and improve the engine,the AI helped me a lot in Search.hpp,and provides me a lot of ideas,and i ran hundreds of tests to check and decide what to change or remove.

## 2. Ideas and techniques taken from other engines

Stockfish and its contributors: search heuristics such as singular extensions, internal iterative reduction, ProbCut, continuation and correction history, hindsight-based depth adjustment, and endgame scale factors.
Cuckoo-table repetition detection (Marcel van Kervinck's algorithm, as adopted by Stockfish).
Late-move reductions, history heuristics and move-ordering ideas shared across the computer chess community.

## 3.NNUE network and Train data

1. Evaluation network
Architecture: Pure K32H3, a network following the design used by Stockfish (nnue-pytorch), with SparkFish's own input features and sizes.
Inference code (accumulator updates, SIMD, quantisation) is written for SparkFish.
Network file format :NNUE,L1=1024
2. Training data
Source datasets: https://huggingface.co/datasets/official-stockfish/master-binpacks/tree/main
Totals: pipeline throughput ~123.4 billion positions, ~39.9 billion valid, ~24.4 billion unique. 
These positions carry evaluations produced by Leela Chess Zero and Stockfish
I am very sorry,for limit PC and cloud calculate hours,even I have Datagen functions,it is still a big challenge for me to put out my NNUE networktrained my self-play datasets.

## 4. Training tools
Trainer: NNUE-pytorch
Hardware and training time: RTX 4050 laptop,Ryzen 7 7435H PC with 32GB ram.
For cloud GPU training:A10/V100 GPU

## 5. Libraries and resources
Syzygy tablebase probing: Fathom, MIT
Opening book: None
Test openings: None
Testing tools: Cutechess-cli/Fastchess-GUI

## 6. Use of AI tools
Most Parts of the code in current version were written or revised with the help of AI assistants 
The author directed the design, reviewed changes, and verified them with perft, bench, and SPRT testing.

## 7. Naming history
Some identifiers (Sparkchess/Valkyrie) came from an earlier internal version.

## 8. Licence

SparkFish is released under AGPL-V3 after 4.1 DEV.
