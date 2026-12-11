::: {custom-style="Article Title"}
How much can consistency repair improve temporal relation extraction? A bound from predictions alone
:::

::: {custom-style="Article Authors"}
Lijo M Jose^1^, Nikhila KN^1,\*^ and Deepu Benson^2^
:::

::: {custom-style="Affiliation"}
^1^ Manipal Institute of Technology Bengaluru, Manipal Academy of Higher Education, Manipal, India

^2^ Independent Researcher, India

\* Corresponding author: Nikhila KN
:::

# Abstract

A temporal relation extractor can contradict itself even when most of its pairwise predictions are correct. Removing assertions can restore consistency, but the number of inconsistent documents tells us little about the possible gain in accuracy. We present a diagnostic for event start-time predictions that bounds the improvement in exact-label micro-F1, the harmonic mean of pooled precision and recall, before reference labels are consulted. It applies to repairs that withdraw assertions and cannot restore any one of them without reviving a contradiction. The diagnostic localizes contradictions, bounds the number of removable assertions, and converts that count into an upper bound on score gain. On released neural predictions for the Temporal and Causal Relations corpus, ten of 25 documents were inconsistent. Nonetheless, a linear-time calculation ruled out a gain of one F1 point: the upper bound was 0.6180 points. With the references revealed, the best of 12,757,500 eligible repairs gained only 0.2873 points. On out-of-fold lexical predictions for 20 OmniTemp training documents, the bound was inconclusive. A reference-assisted repair gained 2.2840 points, whereas exact confidence-weighted repair reduced F1 despite retaining more assertions than confidence-ordered insertion. These cases show how a benchmark can distinguish a structural limit on repair from a poor choice of which assertions to withdraw.

::: {custom-style="Keywords Line"}
**Keywords:** temporal relation extraction; temporal annotation; consistency repair; evaluation methodology; partial orders; abstention
:::

# 1 Introduction

Suppose a system reading a news report predicts that a vote preceded an announcement, the announcement preceded a resignation, and the resignation preceded the vote. All three predictions cannot be true. Withdrawing any one of them fixes the contradiction. Which withdrawal improves agreement with a human annotator depends on what the text says. Now add a second contradiction sharing the same suspect prediction. Withdrawing that one assertion may preserve more of the document than fixing each contradiction separately. In both examples, knowing that the document is inconsistent is only the start of an evaluation.

For temporal relation extraction, the distinction matters because a missed relation, a wrong relation, and a contradiction have different consequences. A timeline application may require a consistent output even if that requirement costs some correct assertions. A benchmark comparing extractors asks a different question: *could correcting inconsistencies alone plausibly improve the reported score?* Running three solvers and finding no gain does not distinguish a bad choice by all three from an input on which no solver of that kind could do appreciably better.

We study repairs that keep a prediction or withdraw it. A repair is **nonredundant** if no withdrawn assertion can be put back individually while preserving consistency. This includes every minimum-cost repair when all deletion costs are positive. It does not allow a system to withdraw an otherwise compatible prediction solely because it looks unreliable. The restriction makes it possible to attribute changes to logical repair. It also makes clear when another intervention, such as changing a label or rereading the text, deserves evaluation.

Our contribution is an evaluation procedure. From the predicted labels alone it returns an upper bound on the gain in exact-label micro-F1 over **all** nonredundant repairs. With reference labels available to an evaluator, it can be supplemented by an exact score range or by separately certified attainable and upper bounds. We apply it to two existing English-language prediction settings, compare it with ordinary confidence-based repair, and supply code, test cases and document-level results. The main empirical finding is asymmetric: a one-point gain is impossible on one frozen prediction set and demonstrably possible on the other. This is a statement about those outputs and scoring rules, not a ranking of the two corpora or evidence that a particular classifier is generally more repairable.

# 2 Temporal resources and prior work

Temporal evaluation has long distinguished pairwise labels from the information implied by a timeline. TempEval-3 used a temporal-awareness evaluation that takes inferred relations into account (UzZaman et al., 2013). The multi-axis annotation scheme underlying MATRES instead gives a practical interpretation to comparisons between the start points of selected events (Ning, Wu, & Roth, 2018). An equality of starts need not mean equal durations. We use this point interpretation and score only the candidate pairs actually annotated. A bound for these scores need not apply to an evaluation that gives credit for an inferred relation.

Dependencies between temporal decisions are well established. Ning et al. (2017) used structured learning; Ning, Feng, et al. (2018) jointly reasoned about temporal and causal relations; and Ning et al. (2019) combined a neural relation classifier with global inference. More recently, Jin et al. (2023) examined the tension between consistency and informativeness. Eirew et al. (2025) introduced OmniTemp and inferred global temporal graphs from language-model predictions. Meir and Bar (2025) studied accuracy and consistency in temporal classification, including confidence-guided cycle removal. A decoder with access to alternative class scores can replace a wrong BEFORE with AFTER. Our repair must either keep BEFORE or abstain. A comparison of their headline scores with ours would confound different prediction tasks. Our question concerns the room for improvement *after* the original candidate set and its winning labels have been fixed.

There are also precise antecedents outside language processing. Representing point relations as constraints and minimizing violations belongs to the Point Algebra minimum constraint satisfaction problem (Osipov et al., 2024). Finding minimal inconsistencies in temporal constraints predates the present study (Liffiton et al., 2005). Strongly connected directed graphs can be decomposed via the biconnected blocks of their undirected graphs (Wu & Grumbach, 2010), and database research has studied extrema of numerical answers across minimal repairs (Arenas et al., 2003). We use these connections to solve an evaluation problem: bound a named corpus score without consulting its reference labels, then distinguish that bound from what the actual annotations permit. We do not attribute the underlying graph decompositions, the idea of minimal repairs, or global temporal inference to this work.

# 3 What is being repaired and scored?

Within a document, each event mention has an unknown start time. For each supplied unordered pair of distinct events there is at most one prediction, presented in a known orientation. BEFORE asserts a strict inequality; AFTER reverses it; EQUAL asserts equal starts; VAGUE asserts nothing. A withdrawn assertion also imposes no constraint, but its origin is retained in the edit log. A set of assertions is **feasible** if an assignment of times satisfies all of them. Equalities are indivisible: an equality stored as two directions is still one prediction and costs one edit. No missing pair is invented. Documents have independent time assignments.

A **minimal conflict** is an infeasible set all of whose proper subsets are feasible. Its edges explain why some change is necessary. Its complement is not in general a repair of the whole document: another conflict may survive. A nonredundant repair corresponds instead to a feasible retained set that is maximal under inclusion. It need not have the fewest deletions. In the opening triangle there are three such repairs; in a feasible document there is exactly one, which changes nothing.

We pool counts across the original annotated pairs of each corpus. Let $P$ be the number of decisive predictions (BEFORE, AFTER or EQUAL), $G$ the number of decisive reference labels, and $T$ the number of exact decisive matches. A wrong decisive label on a decisive pair counts as both an incorrect prediction and a missed reference label. If a repair withdraws $k$ predictions, of which $x$ matched the reference, its post-repair score is

$$F(k,x)=\frac{2(T-x)}{P+G-k}.$$

An empty denominator is scored as zero. Raw F1 is $F(0,0)$; **coverage** is the fraction of all annotated candidates on which a system still asserts a relation. Scores are reported as percentages and differences as percentage points. The scoring identity is needed below because it makes the price of withdrawing a correct assertion explicit. It also shows why a corpus bound must be calculated from pooled counts rather than an unweighted average of document bounds.

# 4 A certificate from the predictions

## 4.1 From an edit budget to an F1 bound

**Theorem 1 (score bound).** Suppose $P>0$ and every eligible repair withdraws at most $U$ of the $P$ original assertions. For any reference labels on the fixed candidate set,

$$F_{\mathrm{repaired}}-F_{\mathrm{raw}}\ \leq\ \frac{U}{2P-U},\qquad 0\leq U\leq P.$$

**Proof.** Fix a repair with $k$ deletions. Put $A=P-k$ and let $t$ be the number of correct retained assertions. The raw output also had $x\geq0$ correct assertions among those deleted. Subtracting its score from the repaired score and setting $x$ to zero can only increase the difference. The result is bounded by $2kt/[(A+G)(P+G)]$. If $G\leq A$, substitute $t\leq G$; the desired comparison follows from $(A-G)(P-G)\geq0$. If $G\geq A$, substitute $t\leq A$ and use $(A+G)(P+G)\geq 2A(P+A)$. In either case the gain is at most $k/(2P-k)$, which increases with $k$. For $A=G=0$ the score gain is zero by convention. If $P=0$, no repair can change a prediction. For a fixed $k<P$, the metric step is tight over unrestricted references: make all retained predictions correct and all remaining reference labels VAGUE. Tightness over this hypothetical reference does not imply tightness on a given benchmark.

The inequality is also a decision rule. A target gain $\delta$ on the unit F1 scale requires at least $\lceil 2P\delta/(1+\delta)\rceil$ deletions, even if every deletion helps. For 2,605 predictions, gaining one percentage point requires at least 52 deletions. A graph certificate below 52 therefore settles the question without choosing a solver.

## 4.2 From a temporal graph to an edit budget

Replace a strict comparison by a directed arc and an equality by two opposite arcs with one assertion identifier. A contradiction exists exactly when there is a directed cycle containing a strict arc: without one, equality components can be contracted and the remaining strict comparisons topologically ordered. Each minimal conflict is a simple such cycle, since deleting any assertion from a simple strict-bearing cycle leaves a realizable path.

Find the strongly connected components of this expanded graph. Inside each component forget direction, count each original assertion once, and partition the edges into vertex-biconnected blocks, treating a bridge as a singleton. Call a block **active** if it contains a strict assertion. Every conflict cycle lies entirely in one active block. Appendix A shows the converse at the edge level: the union of the active blocks is exactly the set of assertions in some minimal conflict. Any assertion outside that union must be retained by every nonredundant repair. Otherwise, restoring it would produce a minimal conflict containing it. All remaining repair choices can be made independently in the active blocks, even when two blocks share an event.

**Theorem 2 (structural edit budget).** If active block $B$ has $m_B$ original assertions on $n_B$ events, every nonredundant repair deletes at most

$$U_{\mathrm{rank}}=\sum_B(m_B-n_B+1)$$

assertions. Both the blocks and the bound can be computed in time linear in the input graph size.

**Proof.** A maximal feasible retained set in a connected block must still connect all its events in the undirected graph. Otherwise some original assertion joins two different retained components. Shift the times assigned to one component by a constant to satisfy that assertion, whether it is an equality or a strict comparison. This preserves every internal constraint and allows the assertion to be restored. Cross-block feasibility follows because no minimal conflict crosses blocks. Thus each block retains at least $n_B-1$ edges. Summing the remaining edit budgets proves the claim. Strong-component and undirected block traversals each take linear time.

The quantity $m_B-n_B+1$ is the ordinary cycle rank, hence the number of edges in excess of a spanning tree. Applying it to every connected component of the *whole* undirected graph also gives a valid bound. That cheaper conceptual shortcut counts consistent cycles as opportunities for repair. Comparing the whole-graph and active-block figures measures the cost of ignoring which cycles can actually contradict one another.

## 4.3 A sharper count when conflict blocks are small

Inside an active block, partition the edges into maximal chains whose internal vertices have degree two. A block that is a single cycle counts as one chain. A simple cycle using one edge of a chain must traverse the whole chain, so all its edges occur in exactly the same minimal conflicts. A nonredundant repair cannot delete twice on that chain. We can therefore try one representative edge per selected chain and check feasibility on the original assertions. Retain the feasible masks for which undoing any single deletion restores a conflict. A retained mask represents the product of the lengths of its selected chains in distinct concrete repairs. The largest mask size gives the exact maximum number of edits in that block.

For cycle rank $r>1$ there are at most $2r-2$ branching vertices by the degree sum, and hence at most $3r-3$ chains. Enumerating masks takes exponential time in the number of chains; lengthening a chain does not add a binary choice. Our implementation tries at most 17 chains per block and can enumerate vertex orders on small strict-only blocks. An unresolved block keeps its safe cycle-rank cap. Summing those caps and the solved maxima gives a valid corpus bound even when enumeration stops early. A small bound rules out a score target. A large bound says only that this test has not ruled it out.

# 5 Study design and resources

**Prediction sets.** The Temporal and Causal Relations corpus (TCR; Ning, Feng, et al., 2018) provides an external prediction set. We used the released pre-inference softmax output of the MATRES-trained neural model of Ning et al. (2019), seed 102. We matched each of its 2,646 ordered candidate keys to the corresponding reference key across all 25 documents. The imported predictions reproduced the authors' raw accuracy, precision, recall and F1 to four decimal places (0.7850, 0.7973, 0.7850 and 0.7911). We selected this older model because its publicly released *pre-repair* predictions permit an exact check of the candidate denominator and avoid attributing an earlier decoder's decisions to our repair.

For OmniTemp (Eirew et al., 2025), we used all 20 official training documents, IDs 11–30, with supplied event mentions and 2,401 annotated pairs. We generated out-of-fold predictions: document ID modulo five specified the fold, with 16 documents for fitting and four for prediction. A four-class logistic classifier used the mention strings, nearby tokens, relative positions, distance and intervening temporal cues. The vocabulary was fit on the training folds. Neither relation labels nor coreference fields, annotation indices or document IDs were features. There was no hyperparameter search (regularization parameter 1; L-BFGS optimizer). The classifier supplies reproducible predictions in a contrasting regime with more conflicts and some predicted equalities. Its scores are **not** predictions or results of Eirew et al.'s system. We did not open the official OmniTemp or MATRES test splits. Table 1 gives the counts on the two inputs.

**Table 1**  Inputs to repair. Support counts original predictions that occur in a minimal conflict. Reference counts are shown for transparency and are not used by the prediction-only calculation.

| Quantity | TCR: released neural | OmniTemp: out-of-fold lexical |
|:---|---:|---:|
| Documents / inconsistent documents | 25 / 10 | 20 / 19 |
| Annotated candidate pairs | 2,646 | 2,401 |
| Decisive predictions / decisive references | 2,605 / 2,646 | 2,324 / 2,125 |
| Correct decisive predictions | 2,077 | 1,212 |
| Predicted EQUAL / original VAGUE | 0 / 41 | 13 / 77 |
| Assertions in conflict support | 64 | 709 |
| Active blocks | 10 | 23 |
| Largest block: events / assertions | 8 / 17 | 14 / 90 |

**Evaluation boundary.** The solver input and evaluation labels were written to separate files with separate hashes. The prediction-only program reads event identifiers, candidate endpoints and winning labels; it ignores confidence scores. The gold-assisted analyses use the references *after* prediction and serve as diagnostics, never as inference methods. The one-point threshold was chosen retrospectively after earlier pilot results had been examined. No decision here is a preregistered test. Because the corpora and predictors differ simultaneously, we analyze them separately.

**Comparison methods.** The cycle-greedy baseline repeatedly drops the least expensive assertion on a witnessed contradiction. This is our equality-aware reference implementation, not a reproduction of the full Meir–Bar system. Confidence-ordered insertion scans predictions from highest to lowest weight, keeping each if feasible. The primal–dual baseline reduces residual weights on a witnessed conflict until an assertion reaches zero, then tries to restore deletions after the conflicts have been removed. The exact method minimizes the total integer weight deleted, taking each winning-class probability times 1,000 and rounding half up. Its dynamic program builds ordered tie classes within an active block; singletons and classes connected by equality assertions suffice. We cross-checked its cost against rank-based mixed-integer formulations on the whole document and on blocks, and against an implicit hitting-set solver. A separate equality-contraction and topological-order check verifies each retained set. These weights measure the model's stated confidence; they were not calibrated as losses for a downstream application.

**Reference-assisted evaluation.** On TCR we enumerated all locally maximal feasible subsets in each active block twice: once by direct subset feasibility and once by vertex orders, requiring a retained reverse path for every omitted arc. We deduplicated repeated orders. For each block we recorded the number of repairs for each pair $(k,x)$ of edits and correct labels lost. Combining those tables by convolution across independent blocks and documents gives the attainable corpus scores. It does not treat any one order as a separate repair if the retained edges are identical.

For OmniTemp the larger mixed blocks made exhaustive enumeration impractical under the chosen limits. Instead, we kept every correct assertion and all assertions outside the support, checking that this joint set was feasible on these inputs. We then added remaining assertions in 36 fixed or seeded orders per block. We kept the repair deleting the most incorrect assertions and verified that no deleted assertion could be restored. This yields an *attained lower bound on the best score*. For an upper bound, let $W$ be the number of incorrect assertions in the support. Hypothetically deleting all $W$ and no correct assertion gives $2T/(P+G-W)$: withdrawing a correct match cannot improve F1, and a nonredundant repair cannot withdraw an incorrect assertion outside the support. This upper endpoint need not be feasible.

**Computational checks.** Rank-based truth tables compared the claimed conflict support with the actual union of minimal infeasible subsets for every partial graph on three through five labeled events (64, 4,096 and 1,048,576 graphs). There were no mismatches. Complete repair-cardinality histograms agreed on all 4,160 three- and four-event graphs; the metric inequality passed 55,228 finite count configurations. The exact cost program agreed with rank enumeration on 684 weighted graphs on three to six events. These checks complement the proofs; they do not establish behavior on future corpus samples.

**Use of generative AI.** OpenAI ChatGPT/Codex assisted with drafting proof arguments, implementing and checking analysis code, and preparing manuscript text. The numerical results come from the supplied programs and frozen inputs. The language model did not supply reference annotations.

# 6 Results

## 6.1 How much improvement can be ruled out before reading the references?

On TCR, 40% of documents needed repair, yet only 64 of the 2,605 decisive predictions belonged to any minimal conflict. Treating all 64 as removable still leaves a bound above one point. Many of them cannot be removed together in a nonredundant repair. The linear cycle-rank bound lowers the edit cap to 32, enough to rule out a one-point gain. Solving all ten active blocks lowers the maximum to 30. In contrast, on the OmniTemp predictor, 709 of 2,324 assertions were in the support, and even the refined calculation leaves an upper bound of 12.8703 points (Table 2). Nine of its 23 blocks retained a conservative cap. On neither input did splitting a conflicting strongly connected component cut the support below the component's internal assertions. In particular, TCR contains no predicted equality: its useful linear bound follows from ordinary directed-cycle localization and cycle rank.

**Table 2**  Bounds on corpus micro-F1 gain over raw predictions, in percentage points. The middle columns use predictions alone. The last column uses references and concerns the best attainable nonredundant repair.

| Predictor | Whole-graph rank | Support size | Active-block rank | Refined cap | Best gain with references |
|:---|---:|---:|---:|---:|---:|
| TCR | 44.2015 | 1.2437 | 0.6180 | 0.5792 | 0.2873 (exact) |
| OmniTemp | 77.2017 | 17.9995 | 13.5043 | 12.8703 | 2.2840–4.6234 |

For TCR the refined prediction-only bound is the fraction $30/(2\times2605-30)=3/518$ on the unit F1 scale. With the actual references, the best of **12,757,500** nonredundant corpus repairs withdrew 19 wrong labels and no correct ones. Its F1 was 79.3960%, versus 79.1087% before repair; the worst repair scored 78.5837%. Of the 528 incorrect decisive predictions, 497 lay outside every minimal conflict. Their errors were invisible to this type of consistency check. Figure 1 shows why edit count alone cannot select a good repair: at each count, which assertions are removed determines the score. Restricting every document to the edit count used by the minimum-cost method further lowers the best possible score to 79.2518% (12 edits in total; one correct label lost).

![Attained upper and lower TCR scores by number of assertions withdrawn.](tcr_frontier.png){width=5.8in}

**Fig. 1**  Exact attainable extrema at each corpus deletion count on TCR. Circles mark the best score at that count and open squares the worst. The reference line is the raw output. Intermediate scores between the markers need not be attainable.

On OmniTemp, the explicitly verified gold-assisted repair withdrew 179 incorrect assertions without losing a correct one, giving 56.7681% versus 54.4842% raw. There were 348 incorrect assertions in the support, yielding an upper bound of 59.1075%. Thus a gain exceeding two points exists on these predictions. Neither endpoint is a prediction of what a deployable solver will achieve. In particular, a model choosing which assertions to withdraw sees no signal equivalent to our knowledge of which of those assertions were correct.

## 6.2 What did feasible, confidence-based repairs actually achieve?

All four repair methods returned feasible graphs for all 45 documents. All four exact formulations agreed on the optimal deletion cost for every document, with matching lower and upper bounds. They need not select the same optimum when several deletion sets tie. Table 3 reports scores for the tie-breaking rule of the dynamic program.

**Table 3**  Repairs of the same frozen predictions. “Lost” counts correct assertions withdrawn. Cost is total confidence weight deleted. Coverage and F1 are percentages. Raw output has no repair cost.

| Predictor | Repair method | Cost | Edits | Lost | Coverage | F1 |
|:---|:---|---:|---:|---:|---:|---:|
| TCR | Raw | — | 0 | 0 | 98.45 | 79.109 |
| TCR | Cycle greedy | 5,416 | 14 | 4 | 97.92 | 79.167 |
| TCR | Confidence insertion | 4,587 | 12 | 4 | 98.00 | 79.137 |
| TCR | Primal–dual + reinsertion | 4,597 | 12 | 3 | 98.00 | 79.175 |
| TCR | Exact minimum cost | 4,587 | 12 | 4 | 98.00 | 79.137 |
| OmniTemp | Raw | — | 0 | 0 | 96.79 | 54.484 |
| OmniTemp | Cycle greedy | 54,451 | 111 | 54 | 92.17 | 53.389 |
| OmniTemp | Confidence insertion | 41,392 | 83 | 38 | 93.34 | 53.779 |
| OmniTemp | Primal–dual + reinsertion | 35,637 | 67 | 28 | 94.00 | 54.039 |
| OmniTemp | Exact minimum cost | 33,876 | 65 | 29 | 94.09 | 53.969 |

Confidence-ordered insertion already attained minimum cost in every TCR document. On OmniTemp, exact repair reduced deletion cost by 18.16% relative to insertion and retained 18 additional assertions in aggregate, nine more correct. A paired bootstrap (20,000 document resamples of the fixed predictions) gave a 95% percentile interval of 7.21% to 29.20% for the cost reduction. Its F1 difference relative to insertion was +0.190 points (interval −0.107 to +0.520); relative to the unmodified predictions it was −0.515 points. The resampling holds fitted predictors fixed, and the cross-validation training sets overlap. It does not estimate uncertainty over retraining or over new domains. With a positive top-two probability-margin cost, the exact method's OmniTemp cost saving over insertion fell to 6.42%. Optimizing the given cost is meaningful for retention, but it neither optimizes F1 nor gives a uniquely fastest solver.

**What an editable equality changes.** Eleven of OmniTemp's 13 equalities lay in the conflict support. Forcing every predicted equality to remain raised the optimal deletion cost from 33,876 to 41,785; allowing equality edits reduced cost by 18.93% relative to forced retention, with a strict difference in five documents. In one block of document 15 a single equality tied two events connected by strict precedence paths. Retain the equality, and every such path must be cut (minimum total cost 1,627); withdraw it for 906, and the remaining strict graph is already feasible. Treating an equality as two independently deletable arcs would misprice this choice. The example explains the mechanism without assuming that all five documents have that structure. TCR, where no equality was predicted, is a negative control for this ablation.

# 7 Discussion

The TCR result changes the interpretation of a failed accuracy experiment. A better confidence function might change *which* edges disappear, but as long as the method only removes predictions necessary to restore consistency, no choice can produce a one-point gain on this input. A researcher seeking more than that must investigate a different intervention: reread ambiguous examples, reconsider a pair's label, or recover missing candidate relations. A consumer that requires a realizable timeline may still reasonably prefer the repaired output. Consistency and benchmark accuracy answer different questions.

OmniTemp illustrates the reverse diagnostic. There is enough conflict among wrong predictions to permit a sizeable gain, yet all the tested deployable methods scored below the raw output. Giving a solver enough time to close its optimization gap cannot by itself fix this discrepancy: the minimum of the stated objective is already known. Here the more useful experiment would test what textual or contextual evidence distinguishes a correct edge from an incorrect one *inside the same conflict*. It should compare methods at matched coverage as well as under their own policies. The two settings do not identify why the opportunities differ: corpus density, label distribution, model training and prediction quality all vary.

For benchmark maintainers, the most useful additional release is often the pre-inference prediction file. At minimum it needs stable document and event identifiers, candidate direction, winning labels including VAGUE, and the scoring convention; alternative scores are needed only to compare confidence-based rules. Report the raw score and coverage, the prediction-only bound, whether it decides a target chosen in advance, and the strongest attainable result established with references. Preserve separate labels for an original VAGUE and an assertion withdrawn in repair. This allows another group to tell whether a supervised improvement came from choosing better edits or simply from changing what was scored.

**Limitations.** The study covers two English-language prediction settings, one released model seed and one deliberately simple development classifier. It provides no estimate of how often the certificate will be informative for current encoders, language models or other languages. No official OmniTemp test result is reported. The point model excludes interval relations, multi-axis interactions and multiple conflicting predictions for a pair. The theorem does not bound relabeling, closure-aware evaluation, document-macro F1 or arbitrary selective abstention. The OmniTemp oracle is bounded rather than sharp. The finite-corpus figures are exact where stated; their relevance to new inputs is empirical. A prospective replication should freeze an independent contemporary predictor, untouched documents, candidate policy and target gain, publish the prediction-only calculation, and only then score against the references.

# 8 Conclusion

A contradiction count tells us that an extractor's output cannot be used as a single timeline. It does not tell us whether withdrawing contradictory assertions can materially improve its score. For nonredundant repair, the structure of the predicted graph gives a directly checkable limit: a cap of 32 deletions rules out a one-point gain on the released TCR predictions. The OmniTemp development case shows why the second stage matters: when the screen is inconclusive, reference-assisted analysis can establish real room for improvement that confidence minimization fails to exploit. Reporting both kinds of evidence makes a small change in F1 interpretable.

# Appendix A. Why the active blocks give exactly the conflict support

It suffices for Theorem 2 that every conflict lies in an active block. The stronger claim, used when reporting support size, is that every edge in an active block occurs in a minimal conflict. The following proof covers the case of editable equalities, where a path that uses equality arcs alone need not witness an inconsistency.

Inside a strongly connected component, mark every original assertion on a directed simple cycle containing a strict arc. Every strict arc is marked: take a simple return path. Consider an all-equality simple cycle $Q$ that shares a marked edge with a strict-bearing directed simple cycle $C$. The endpoints of the common edge are two intersection vertices. Split $Q$ at all its intersections with $C$. For any resulting segment not already in $C$, its interior is disjoint from $C$ and at least one of the two complementary directed portions of $C$ between its endpoints contains a strict arc. An equality segment can be traversed in either direction; traverse it so that it closes the strict-bearing portion. This marks the segment. Thus a directed simple cycle is either entirely marked or entirely unmarked; a two-arc backtrack on one equality cancels when original edges are counted modulo two.

Now traverse any *undirected* simple cycle $Z$ in the component. Replace each backward traversal of a strict arc by a simple directed return path. The replacement path and original arc form a marked cycle. The resulting directed closed walk decomposes into directed simple cycles. In edge incidence modulo two, $Z$ is the sum of that walk and the replacement cycles. Projecting this sum onto marked edges leaves only cycles or zero, so the projected edge set has even degree at every vertex. No nonempty proper subset of the edges of a simple cycle has this property. Hence $Z$ too is entirely marked or entirely unmarked.

Within a nontrivial undirected biconnected block, any two edges belong to a common undirected simple cycle, so the marking is constant on the block. Every block containing a strict assertion is marked. Conversely each marked edge has a strict witness cycle, which lies in one block. A bridge cannot be a strict arc internal to a strongly connected component under the single-assertion-per-pair convention. No directed cycle spans different strongly connected components. This proves the exact support characterization.

The support interpretation is sharp across the family of nonredundant repairs. For any marked assertion $e$ choose a minimal conflict containing it, omit $e$, then extend the remaining feasible part of that conflict greedily to a maximal feasible subset of the full input. Its complement is a nonredundant repair that withdraws $e$. Conversely, a nonredundant repair cannot withdraw an assertion outside support, as shown in Section 4.2. This is a statement about possible edits, not evidence that any particular supported assertion is factually wrong.

# Data and code availability

Online Resource 1 accompanies this manuscript: it contains the repair and evaluation programs, pinned input manifest, document-level counts, oracle tables, and instructions for rebuilding the analysis. The [TCR predictions and data](https://github.com/qiangning/NeuralTemporalRelation-EMNLP19/tree/f3015d5588b74341d98668d5a04897bea467c2ea) and [OmniTemp release](https://github.com/AlonEirew/event-relation-resources/tree/e4ea4055fbfeae79ac570252a18f198acaf2da5a/tre_datasets/OmniTemp) are obtained from their original distributors. The supplement excludes corpus text, annotations and score vectors so that users obtain them under the upstream terms. The software and derived results are publicly available at <https://github.com/lijomjose/temporal-graph-repair-reproducibility>. A permanent archive DOI and software licence remain pending author agreement.

# References

Arenas, M., Bertossi, L., Chomicki, J., He, X., Raghavan, V., & Spinrad, J. (2003). Scalar aggregation in inconsistent databases. *Theoretical Computer Science, 296*(3), 405–434. <https://doi.org/10.1016/S0304-3975(02)00737-5>

Eirew, A., Bar, K., & Dagan, I. (2025). Beyond pairwise: Global zero-shot temporal graph generation. In *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing* (pp. 31440–31458). Association for Computational Linguistics. <https://doi.org/10.18653/v1/2025.emnlp-main.1601>

Jin, X., Wen, H., Du, X., & Ji, H. (2023). Toward consistent and informative event-event temporal relation extraction. In *Proceedings of the First Workshop on Matching From Unstructured and Structured Data* (pp. 23–32). Association for Computational Linguistics. <https://doi.org/10.18653/v1/2023.matching-1.3>

Liffiton, M. H., Moffitt, M. D., Pollack, M. E., & Sakallah, K. A. (2005). Identifying conflicts in overconstrained temporal problems. In *Proceedings of the Nineteenth International Joint Conference on Artificial Intelligence* (pp. 205–210). IJCAI. <https://ijcai.org/proceedings/2005/153>

Meir, A., & Bar, K. (2025). Can LLMs help encoder models maintain both high accuracy and consistency in temporal relation classification? In *Proceedings of the 18th International Natural Language Generation Conference* (pp. 716–733). Association for Computational Linguistics. <https://aclanthology.org/2025.inlg-main.41/>

Ning, Q., Feng, Z., & Roth, D. (2017). A structured learning approach to temporal relation extraction. In *Proceedings of the 2017 Conference on Empirical Methods in Natural Language Processing* (pp. 1027–1037). Association for Computational Linguistics. <https://doi.org/10.18653/v1/D17-1108>

Ning, Q., Feng, Z., Wu, H., & Roth, D. (2018). Joint reasoning for temporal and causal relations. In *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics*, vol. 1 (pp. 2278–2288). Association for Computational Linguistics. <https://doi.org/10.18653/v1/P18-1212>

Ning, Q., Subramanian, S., & Roth, D. (2019). An improved neural baseline for temporal relation extraction. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing* (pp. 6203–6209). Association for Computational Linguistics. <https://doi.org/10.18653/v1/D19-1642>

Ning, Q., Wu, H., & Roth, D. (2018). A multi-axis annotation scheme for event temporal relations. In *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics*, vol. 1 (pp. 1318–1328). Association for Computational Linguistics. <https://doi.org/10.18653/v1/P18-1122>

Osipov, G., Pilipczuk, M., & Wahlström, M. (2024). Parameterized complexity of MinCSP over the Point Algebra. In *32nd Annual European Symposium on Algorithms*, LIPIcs, 308 (pp. 93:1–93:15). Schloss Dagstuhl – Leibniz-Zentrum für Informatik. <https://doi.org/10.4230/LIPIcs.ESA.2024.93>

UzZaman, N., Llorens, H., Derczynski, L., Allen, J., Verhagen, M., & Pustejovsky, J. (2013). SemEval-2013 Task 1: TempEval-3: Evaluating time expressions, events, and temporal relations. In *Proceedings of the Seventh International Workshop on Semantic Evaluation* (pp. 1–9). Association for Computational Linguistics. <https://aclanthology.org/S13-2001/>

Wu, Z., & Grumbach, S. (2010). Feasibility of motion planning on acyclic and strongly connected directed graphs. *Discrete Applied Mathematics, 158*(9), 1017–1028. <https://doi.org/10.1016/j.dam.2010.02.001>
