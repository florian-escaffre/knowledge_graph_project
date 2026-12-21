# Supervisor meeting – 22 December, 11:00

## 1. What to say first (30 seconds)

> We turn Engipedia articles into a knowledge graph, and then ask it questions. Everything runs on local AI models.
> Since last time, we compared several models, fixed two problems, and ran the whole chain for the first time: articles → graph → answers.

## 2. What we did

1. **Compared AI models** on the same 6 articles (Google and Mistral models, with Llama 3.1 as the reference).
2. **Fixed empty graphs.** Ollama was cutting off our instructions without any error message. We raised its limit.
3. **Fixed backwards links.** Models wrote "Iran Khodro is made up of Aidco". We changed the link in the schema and added an example to the instructions.
4. **Built a small graph** from 9 articles (about 8 minutes, model: ministral-3:8b).
5. **Asked it 14 of our 45 evaluation questions.**

## 3. Model comparison

| Model | Valid graphs | Mean time | Aidco links correct? | Comment |
|---|---|---|---|---|
| ministral-3:3b | 6/6 | 40 s | Yes | Smallest and fastest, few links |
| ministral-3:8b | 5/6 | 45 s | Yes | Clean results, 1 timeout |
| gemma3:4b | 6/6 | 50 s | No | Most links, many wrong |
| gemma3:12b | 6/6 | 109 s | Yes | Slow, few links |
| **gemma4:e4b** | 6/6 | 179 s | Yes | Most complete good links, but about 4 times slower than ministral-3:8b |
| gemma4:12b | 1/6 | – | No result | 5 timeouts (limit: 300 s): too slow for this laptop |
| llama3.1:8b (reference) | 6/6 | 56 s | No | Says "Aidco makes SAIPA" |

**Two candidates:**

- **ministral-3:8b**: fast and clean. Used for the demo.
- **gemma4:e4b**: found links that ministral-3:8b missed, such as "Iran Khodro makes the Logan". It still creates duplicates (B High Spec as both a product and a system).

The table does not prove which model is best: 6 articles, 1 run each, and we judged the links by reading them. The times are for our laptop (4 GB GPU), and a bigger GPU could change the ranking.

## 4. Show the graph

Open `data/demo/graph_simple.png`. Point at:

- **Good:** Iran Khodro and SAIPA → part of → Aidco. This link was backwards before.
- **Good:** IRIS is linked to the 5 indicators it calculates (GMF, PIMOF, 6PC, TRT, Weibull).
- **Wrong:** "Renault Pars is part of Aidco". In the article, Aidco only owns 49 %, and Renault owns 51 %. Our schema has no "owns" link.
- **Missing:** Iran Khodro also makes the Logan, but the link is not there.
- **Duplicate:** the Logan exists 3 times ("Logan", "Tondar 90", "Logan (Tondar 90)").

## 5. Show the answers

Open `data/demo/answers.md`. We compared the 14 answers with the expected ones by hand:

- **12 correct**
- **1 correct but incomplete** (Q13, PIMOF vs GMF: it leaves out the difference in countries covered)
- **1 with an invented detail** (Q07, below)

| Question | Answer | Verdict |
|---|---|---|
| Q14: Which tool is the reference for GMF and PIMOF? | IRIS | Correct |
| Q43: Renault Pars revenue in 2023? | Says the information is not available | Correct: it does not invent |
| Q07: Through which company do Iran Khodro and SAIPA hold shares in Renault Pars? | Aidco, 49 % – but adds "50 % each" | The 50 % is **invented** |

**Be honest about this:** Cognee gives the model the article text as well as the graph. For example, "51 %" is not in the graph, so that answer came from the text. With only 9 short articles, good answers do not yet prove that the graph helps.

## 6. What to discuss

1. **How do we prove the graph is useful?** Our idea: ask the same questions with and without the graph, and compare.
2. **How should we score the system?** Are our 45 questions a good test set?
3. **Schema:** should we add an "owns" link? How big can the schema get?
4. **Quality or speed?** gemma4:e4b finds better links, ministral-3:8b is about 4 times faster. Which matters more?
5. **Computing power:** the laptop GPU has only 4 GB. Can we run the full set of articles on Onyxia?

## 7. Next steps

1. Merge duplicates (Logan / Tondar 90) and improve the schema.
2. Build the graph on the 38 evaluation articles and ask all 45 questions.
3. Compare answers with and without the graph.
4. Then use all the articles.

## 8. Questions he may ask

- **What is a knowledge graph?** Things (companies, products, tools) connected by named links.
- **What is Cognee?** The library that runs the chain: it calls the AI model, stores the graph and answers questions.
- **What is the schema?** The list of types and links the model is allowed to use.
- **Why local models?** The project is set up to run fully locally, with no external API.
- **Why not simply use the biggest model?** It is slower and does not fit in our GPU memory.
- **Is the link problem solved?** For Aidco, 4 of the 7 models get it right, 2 get it wrong and 1 timed out. But Aidco is also the example in our instructions, so we must check other articles.
- **How do you measure quality?** Automatically: valid graphs, time, number of things and links, and whether names appear in the text. Correct links are still checked by hand.
