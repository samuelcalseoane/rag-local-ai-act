# Manual review of the answers

**English** · [Español](revision_manual.md)

The automatic metrics in `rag eval` check retrieval, citations and abstention, but not whether the **conclusion** is correct. A model can cite the right article and still draw the opposite conclusion. So every answer to the 18 questions that the document does cover was checked by hand against the text of the Regulation.

Runs reviewed: `results/20261216-131940.json` (gpt-oss:20b) and `results/20261216-132315.json` (qwen2.5:7b).

Criteria: **correct** if the conclusion matches the law; **partial** if it is right in substance but contains a secondary error; **wrong** if it states something contrary to the law, or leaves it so incomplete that its meaning changes; **abstention** if it answers "No consta en los documentos" (not found).

| Id | Question (summary) | gpt-oss:20b | qwen2.5:7b |
|---|---|---|---|
| q01 | Definition of an AI system | Abstention | **Wrong**: defines it only by "inference capability", taken from a recital |
| q02 | AI literacy | Correct | Correct |
| q03 | Social scoring | Correct | Correct |
| q04 | Emotion recognition at work | Correct | **Wrong**: quotes Art. 5(1)(f) and concludes it "can be used" |
| q05 | When a system is high-risk | Correct | Correct |
| q06 | AI to screen job candidates | Abstention | **Wrong**: says it is not high-risk (Annex III, point 4, says it is) |
| q07 | Training data | Correct | Correct |
| q08 | Automatic logging | Correct | Correct |
| q09 | Human oversight | Correct | Correct |
| q10 | Deployer obligations | Correct | Correct |
| q11 | Fundamental rights impact assessment | Correct | Correct |
| q12 | Disclosing that users talk to a chatbot | Correct (based on recital 132) | Correct (based on recital 132) |
| q13 | Deep fakes | Correct | **Wrong**: presents the exception for creative works as the general rule |
| q14 | Compute threshold for systemic risk | Correct | Correct |
| q15 | Obligations of general-purpose model providers | Correct | Correct |
| q16 | Regulatory sandboxes | Correct | Correct |
| q17 | Maximum fine for prohibited practices | Abstention | Abstention |
| q18 | Date of application | **Partial**: says it "enters into force" on 2 August 2026 (that is the general date of application) | Correct |

| | gpt-oss:20b | qwen2.5:7b |
|---|---|---|
| Correct | 14 | 13 |
| Partial | 1 | 0 |
| Wrong | 0 | 4 |
| Abstentions | 3 | 1 |
