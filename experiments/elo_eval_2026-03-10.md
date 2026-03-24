# Elo Evaluation Report — 2026-03-10

## Overall Leaderboard

| Strategy                       |      Elo |               95% CI |
|--------------------------------|----------|----------------------|
| committee_graph                |   1560.3 | [ 1465.3 —  1648.0] |
| committee_nograph              |   1525.2 | [ 1432.6 —  1609.9] |
| committee_delibonly            |   1460.6 | [ 1372.2 —  1546.6] |
| committee_graphonly            |   1453.8 | [ 1364.8 —  1542.1] |

## Per-Dimension Ratings

### Claim Quality

| Strategy                       |      Elo |               95% CI |
|--------------------------------|----------|----------------------|
| committee_nograph              |   1539.4 | [ 1456.1 —  1628.8] |
| committee_graph                |   1531.6 | [ 1443.2 —  1625.1] |
| committee_delibonly            |   1523.5 | [ 1428.9 —  1615.0] |
| committee_graphonly            |   1405.6 | [ 1319.3 —  1496.4] |

### Source Attribution

| Strategy                       |      Elo |               95% CI |
|--------------------------------|----------|----------------------|
| committee_graph                |   1606.6 | [ 1521.5 —  1692.2] |
| committee_graphonly            |   1477.8 | [ 1389.6 —  1568.7] |
| committee_nograph              |   1470.8 | [ 1384.5 —  1560.4] |
| committee_delibonly            |   1444.9 | [ 1358.0 —  1531.6] |

### Minority Representation

| Strategy                       |      Elo |               95% CI |
|--------------------------------|----------|----------------------|
| committee_graph                |   1505.5 | [ 1414.3 —  1594.8] |
| committee_nograph              |   1500.9 | [ 1404.5 —  1588.4] |
| committee_graphonly            |   1500.7 | [ 1411.0 —  1592.2] |
| committee_delibonly            |   1492.8 | [ 1399.2 —  1580.6] |

### Coverage

| Strategy                       |      Elo |               95% CI |
|--------------------------------|----------|----------------------|
| committee_graph                |   1641.4 | [ 1558.3 —  1720.5] |
| committee_nograph              |   1507.1 | [ 1425.4 —  1586.3] |
| committee_delibonly            |   1430.2 | [ 1339.7 —  1523.0] |
| committee_graphonly            |   1421.4 | [ 1338.3 —  1507.2] |

## Pairwise Results by Fixture

### age_verification_q1

**committee_graph** vs **committee_delibonly**

- claim_quality: **committee_graph** — Synthesis A provides more distinct and granular claims, particularly separating the technical hurdles (Claim 1) from the political 'regulatory ratchet' (Claim 2) and the specific design-based alternatives (Claim 3).
- source_attribution: **committee_graph** — Synthesis A consistently uses more sources per claim (e.g., 4 sources for Claim 1 and 3 for Claim 2), providing a broader evidence base for the consensus levels than Synthesis B.
- minority_representation: **committee_delibonly** — Synthesis B includes a more nuanced 'Minority Reports' section that explains the reasoning for why certain views were not adopted as majority consensus, providing better context for the deliberation.
- coverage: **committee_graph** — Synthesis A captures a wider range of expert voices across its claims, ensuring that the specific concerns of experts like 04 and 05 are integrated into the main body of the synthesis.
- overall: **committee_graph** — Synthesis A is the superior representation because it demonstrates a higher density of expert support for its claims and better categorizes the different dimensions of the debate (technical, political, and alternative solutions).

**committee_delibonly** vs **committee_graphonly**

- claim_quality: **committee_delibonly** — 
- source_attribution: **committee_graphonly** — 
- minority_representation: **committee_delibonly** — 
- coverage: **committee_graphonly** — 
- overall: **committee_graphonly** — 

**committee_delibonly** vs **committee_nograph**

- claim_quality: **committee_delibonly** — Synthesis A's claims are more cohesive and better reflect the tension between technical feasibility and regulatory intent, whereas Synthesis B includes some claims that feel like isolated data points (e.g., Claim 6).
- source_attribution: **committee_delibonly** — Synthesis A consistently provides multiple sources for its claims where available, whereas Synthesis B often relies on a single expert for several claims, making them feel less like 'synthesis' and more like individual summaries.
- minority_representation: **committee_nograph** — Synthesis B provides more detailed reasoning for why certain views were relegated to minority reports, offering better context on the deliberation process itself.
- coverage: **committee_nograph** — Synthesis B captures a wider range of the experts' arguments, including the statistical context of harms (expert_05) and the specific global equity data (expert_03) that Synthesis A summarized more briefly.
- overall: **committee_delibonly** — Synthesis A is a better representation of a consensus process; it groups related expert views into stronger thematic claims with higher source density, whereas B reads more like a list of individual expert statements.

**committee_graph** vs **committee_graphonly**

- claim_quality: **committee_graph** — Synthesis A provides more specific technical and implementation details, such as mentioning biometric estimation errors and the use of behavioral data for age prediction, whereas B is slightly more generalized.
- source_attribution: **committee_graph** — Synthesis A includes a larger volume of source citations (13 total across claims) compared to Synthesis B (10 total), providing a more robust evidence base for each claim.
- minority_representation: **tie** — Both syntheses effectively use the Minority Reports section to highlight specific expert concerns regarding the Global South and liability incentives, though they select slightly different experts to feature.
- coverage: **committee_graph** — Synthesis A captures the nuance of behavioral data as an alternative (Claim 4) and the specific real-world example of platform withdrawal (Claim 5), which are missing or less detailed in B.
- overall: **committee_graph** — Synthesis A is more comprehensive, utilizing more of the available expert quotes to build a detailed picture of the technical, social, and regulatory arguments discussed in the process.

**committee_nograph** vs **committee_graph**

- claim_quality: **committee_nograph** — Synthesis A breaks down the technical and statistical nuances more effectively, such as the specific effect sizes (r = -0.10) and the 'compliance shield' concept, whereas B uses broader categories.
- source_attribution: **committee_nograph** — Synthesis A provides more granular attribution for specific technical claims (like ZKPs and device-level verification) that are glossed over or merged in Synthesis B.
- minority_representation: **committee_nograph** — Synthesis A identifies more distinct minority positions (Claims 4, 6, and 7) as standalone claims in addition to the minority reports, providing a clearer picture of the fringe technical arguments.
- coverage: **committee_graph** — Synthesis B better captures the 'regulatory ratchet' and surveillance concerns shared by multiple experts (01, 06, 07), which Synthesis A largely relegates to a single minority report.
- overall: **committee_nograph** — Synthesis A is superior because it preserves the specific technical and empirical details of the expert testimony (e.g., ZKPs, effect sizes, and device-level architecture) that Synthesis B generalizes.

**committee_nograph** vs **committee_graphonly**

- claim_quality: **committee_nograph** — Synthesis A includes more specific technical and statistical details, such as the exact effect sizes (r = -0.10 to -0.15) and specific architectural constraints like device-level vs. platform-level verification.
- source_attribution: **tie** — Both syntheses provide excellent source attribution with verified quotes that directly support the claims made.
- minority_representation: **committee_nograph** — Synthesis A identifies more distinct minority positions within the main body (Claims 4, 6, and 7) in addition to the formal Minority Reports, providing a more granular view of the dissent.
- coverage: **committee_nograph** — Synthesis A covers a broader range of topics, including the statistical significance of social media harm and the specific debate over device-level implementation, which are missing or less detailed in B.
- overall: **committee_nograph** — Synthesis A is superior because it captures more nuanced technical and statistical arguments while maintaining a clear structure that distinguishes between consensus, majority, and minority viewpoints.

### ai_education_q1

**committee_graph** vs **committee_delibonly**

- claim_quality: **committee_graph** — Synthesis A provides more nuanced and specific claims, such as the 'de-professionalisation' of expertise and the 'Knight of Swords' reactive posture, whereas Synthesis B uses broader, more generic categories.
- source_attribution: **committee_graph** — Synthesis A consistently provides multiple expert sources per claim (often 3-5), whereas Synthesis B frequently relies on a single expert to support its claims, making them feel less like synthesised views.
- minority_representation: **committee_graph** — Synthesis A integrates minority views more effectively into the main body (Claims 4 and 7) while also providing distinct minority reports that explain the reasoning for their exclusion from the consensus.
- coverage: **committee_graph** — Synthesis A captures a wider range of the experts' metaphorical and thematic language (e.g., the 'Four of Swords', 'Sisyphean effort') and includes more experts in the evidence base for each point.
- overall: **committee_graph** — Synthesis A is a superior representation of a Delphi process; it demonstrates higher levels of agreement through multi-source evidence and offers a more sophisticated thematic breakdown of the expert discourse.

**committee_delibonly** vs **committee_graphonly**

- claim_quality: **committee_delibonly** — Synthesis A provides more distinct and nuanced claims, such as the 'perverse incentive structure' and 'de facto inequality,' whereas Synthesis B relies more on broader, overlapping categories.
- source_attribution: **committee_delibonly** — Synthesis A is more rigorous; Synthesis B includes an 'unverified' source from an 'unknown' expert and a 'failed' source check for Expert 07, which undermines its reliability.
- minority_representation: **committee_delibonly** — Synthesis A does a better job of separating unique expert perspectives into the Minority Reports section, whereas Synthesis B repeats several minority reports and includes some in the main claims without clear distinction.
- coverage: **committee_graphonly** — Synthesis B includes a slightly wider range of expert voices in its main claims (e.g., Expert 02 and Expert 06 are integrated into the claims rather than just relegated to the footer).
- overall: **committee_delibonly** — Synthesis A is the superior academic summary because it maintains higher standards for source verification and provides a clearer structural distinction between consensus, divided, and minority opinions.

**committee_delibonly** vs **committee_nograph**

- claim_quality: **committee_nograph** — Synthesis B identifies more distinct and actionable themes, such as the de-professionalisation of expertise and the specific impact of accountability frameworks, whereas Synthesis A relies more on high-level ideological descriptions.
- source_attribution: **committee_nograph** — Synthesis B uses verified direct quotes for almost all claims, providing better evidence of the experts' actual voices. Synthesis A relies heavily on paraphrasing for its primary consensus claim.
- minority_representation: **committee_delibonly** — Synthesis A provides a much more comprehensive list of minority reports, capturing unique perspectives from experts 02, 06, 07, and 12 that are largely missing or condensed in Synthesis B.
- coverage: **committee_nograph** — Synthesis B captures a wider range of expert voices (12 unique experts cited across claims and reports) compared to Synthesis A, which omits several experts' specific contributions to the main claims.
- overall: **committee_nograph** — Synthesis B is superior because it balances strong, quote-backed claims with a broader inclusion of the expert panel. Its claims are more granular and better reflect the specific professional concerns (like de-professionalisation) raised by the experts.

**committee_graph** vs **committee_graphonly**

- claim_quality: **committee_graph** — Synthesis A identifies more robust, multi-expert themes such as 'de-professionalisation' and 'standardised metrics' as majority/divided views, whereas Synthesis B relegates almost everything except the first claim to 'minority' status.
- source_attribution: **committee_graph** — Synthesis A provides more comprehensive source lists for its claims and avoids using 'unknown/unverified' sources which appear in Synthesis B's first claim.
- minority_representation: **committee_graph** — Synthesis A does a better job of integrating diverse views into the main body (using 'divided' and 'majority' labels) while still providing clear, distinct minority reports.
- coverage: **committee_graph** — Synthesis A captures the 'de-professionalisation' and 'specialist expertise' debate (Claim 5) as a majority view, whereas Synthesis B buries this significant point in the minority reports.
- overall: **committee_graph** — Synthesis A provides a more sophisticated thematic analysis, correctly identifying areas of broad agreement versus genuine division, whereas Synthesis B's structure makes the expert group appear more fragmented than the evidence suggests.

**committee_graph** vs **committee_nograph**

- claim_quality: **committee_graph** — Synthesis A provides more nuanced and specific claims, such as the distinction between 'aggregate resource scarcity' and 'deliberate misallocation,' and uses more evocative, expert-driven terminology like 'Knight of Swords' and 'administrative architecture.'
- source_attribution: **committee_graph** — Synthesis A includes a significantly higher number of sources per claim (up to 5), providing a much stronger evidence base for its assertions compared to Synthesis B, which often relies on only 2 sources per claim.
- minority_representation: **committee_graph** — Synthesis A identifies four distinct minority reports with detailed reasoning for their exclusion from the consensus, whereas Synthesis B only identifies two, missing the 'systemic amnesia' and 'abandonment of aspirations' perspectives.
- coverage: **committee_graph** — Synthesis A captures a broader range of expert perspectives, including the de-professionalisation of staff and the specific psychological impact of systemic exhaustion, supported by a more comprehensive list of expert citations.
- overall: **committee_graph** — Synthesis A is the superior representation of the expert consensus process; it is more thorough in its sourcing, more sophisticated in its thematic categorization, and better at documenting the breadth of dissenting opinions.

**committee_nograph** vs **committee_graphonly**

- claim_quality: **committee_nograph** — Synthesis A provides more cohesive claims that group related expert sentiments effectively, whereas Synthesis B fragments the data into many 'minority' claims that often overlap in substance.
- source_attribution: **committee_nograph** — Synthesis A uses verified direct quotes for all sources, whereas Synthesis B relies heavily on paraphrasing, includes an 'unknown/unverified' source, and has a 'failed' source check for Expert 07.
- minority_representation: **committee_graphonly** — Synthesis B provides a much more granular breakdown of minority reports, capturing specific nuances from experts 01, 07, and 09 that Synthesis A summarizes more briefly.
- coverage: **committee_nograph** — Synthesis A captures the key themes (funding, early intervention, de-professionalisation, legal frameworks, accountability, and moral distress) more efficiently. Synthesis B misses the 'de-professionalisation' theme in its main claims, relegating it to a minority report.
- overall: **committee_nograph** — Synthesis A is superior due to its rigorous use of verified direct quotes and its ability to find common ground (divided/majority) where Synthesis B sees only isolated minority views, making for a more useful consensus document.

### algorithmic_transparency_q1

**committee_delibonly** vs **committee_graph**

- claim_quality: **committee_delibonly** — Synthesis A makes sharper distinctions between technical concepts like 'auditability' vs 'interpretability' and 'operationalization' vs 'legal principle,' whereas B tends to group distinct ideas into broader policy recommendations.
- source_attribution: **committee_graph** — Synthesis B demonstrates much stronger evidence of consensus by citing five different experts for its primary claim, whereas Synthesis A rarely cites more than two experts per claim, making the 'majority' labels feel less supported.
- minority_representation: **committee_graph** — Synthesis B includes a more comprehensive set of minority reports, specifically capturing Expert 04's unique stance on prohibiting automation in high-stakes areas, which is missing from A.
- coverage: **committee_graph** — Synthesis B captures a wider range of the experts' specific policy proposals, such as the right to human review and the specific risks in tax/fraud domains, providing a more holistic view of the deliberation.
- overall: **committee_graph** — While Synthesis A is more analytically precise regarding technical definitions, Synthesis B is a superior representation of a consensus process because it better aggregates multiple voices under single claims and provides a more exhaustive account of the dissenting positions.

**committee_delibonly** vs **committee_graphonly**

- claim_quality: **committee_delibonly** — Synthesis A identifies more nuanced conceptual distinctions, such as the tension between transparency and 'gaming' and the technical distinction between interpretability and auditability.
- source_attribution: **committee_graphonly** — Synthesis B provides a higher density of expert citations per claim, particularly for the majority views, showing stronger consensus across four different experts for Claim 1.
- minority_representation: **tie** — Both syntheses effectively use the Minority Reports section to capture Expert 07's unique sociopolitical critique and other specific technical or legal outliers.
- coverage: **committee_graphonly** — Synthesis B captures a broader range of specific policy recommendations, including the prohibition of full automation in high-stakes cases and the specific requirements for independent auditing.
- overall: **committee_graphonly** — Synthesis B is a more robust representation of the deliberation because it demonstrates higher levels of agreement across more experts while still preserving the critical nuances and minority positions found in the source text.

**committee_nograph** vs **committee_delibonly**

- claim_quality: **committee_nograph** — Synthesis A provides more technical specificity, such as the distinction between LIME/SHAP and the specific categories of high-stakes decisions (liberty, family integrity) that should be prohibited from automation.
- source_attribution: **committee_delibonly** — Synthesis B has a higher rate of verified sources; Synthesis A includes a 'failed' verification for expert_02 in Claim 4, whereas Synthesis B successfully integrates expert_02 across multiple claims.
- minority_representation: **committee_nograph** — Synthesis A's minority reports are more detailed and better explain the reasoning for why those specific views were not adopted into the general consensus, providing better context for the deliberation.
- coverage: **committee_delibonly** — Synthesis B captures the critical tension regarding 'gaming' and evasion (Claim 3) and the legal operationalization challenges (Claim 5), which are significant themes in the expert discourse.
- overall: **committee_nograph** — Synthesis A is slightly stronger because it captures more granular technical and ethical nuances (like post-hoc explanation limits and automation bans) while maintaining a clear structure of agreement levels.

**committee_graphonly** vs **committee_graph**

- claim_quality: **committee_graph** — Synthesis B's claims are more robust and specific, particularly regarding the enforcement power of audits and the adversarial risks of transparency, whereas Synthesis A's Claim 3 and 4 overlap significantly.
- source_attribution: **committee_graph** — Synthesis B correctly identifies a consensus on public-sector mandates (Claim 1) by including five experts who all expressed support, whereas Synthesis A labeled this as 'divided' despite the quotes showing broad agreement.
- minority_representation: **committee_graph** — Synthesis B includes a crucial minority report from Expert 08 regarding the 'roadmap for evasion,' which is a distinct and important counter-argument missing from Synthesis A's minority section.
- coverage: **committee_graph** — Synthesis B captures the tension between transparency and 'gaming' the system, as well as the specific enforcement powers required for auditing, providing a more comprehensive view of the deliberation.
- overall: **committee_graph** — Synthesis B better categorizes the agreement levels (correctly identifying the consensus on the core mandate) and provides a more nuanced look at the risks and enforcement mechanisms discussed by the experts.

**committee_graph** vs **committee_nograph**

- claim_quality: **committee_graph** — Synthesis A provides more specific details on the practical implementation of mandates, such as the distinction between plain-language explanations for citizens and technical auditing for enforcement.
- source_attribution: **committee_graph** — Synthesis A has a much higher density of verified sources per claim (often 3-5), whereas Synthesis B relies on fewer sources and includes a 'failed' verification for expert_02.
- minority_representation: **committee_graph** — Synthesis A provides more detailed reasoning for why minority positions were not adopted into the consensus, offering better context for the deliberation process.
- coverage: **committee_graph** — Synthesis A successfully integrates more expert voices (e.g., experts 01, 02, 03, 04, 05, 06) into its primary claims, whereas Synthesis B feels more fragmented with fewer citations per point.
- overall: **committee_graph** — Synthesis A is a superior representation of the consensus process because it demonstrates broader agreement across the expert pool for its main claims and maintains higher standards for source verification.

**committee_nograph** vs **committee_graphonly**

- claim_quality: **committee_nograph** — Synthesis A makes more nuanced technical distinctions, such as the specific trade-off between auditability and interpretability and the limitations of post-hoc explanation methods like SHAP.
- source_attribution: **committee_graphonly** — Synthesis B has a higher rate of 'verified' sources and successfully includes expert_02, whereas Synthesis A includes a 'failed' source for Claim 4.
- minority_representation: **committee_nograph** — Synthesis A captures a critical dissenting view from expert_08 regarding the potential harms of transparency (roadmap for evasion), which is a significant counter-perspective missing from B.
- coverage: **committee_nograph** — Synthesis A covers a broader range of the technical debate, including the critique of specific explanation methods (Claim 5) and the 'transparency theatre' concept, providing a more comprehensive view of the deliberation.
- overall: **committee_nograph** — Synthesis A provides a more sophisticated representation of the expert discourse by highlighting technical disagreements and systemic risks, whereas B is slightly more repetitive and misses the unique 'harm' perspective of expert_08.

### antibiotic_resistance_q1

**committee_graph** vs **committee_delibonly**

- claim_quality: **committee_graph** — Synthesis A provides more specific technical details, such as 'Zero-Discharge' mandates and blockchain-verified tracking, whereas Synthesis B uses slightly more generalized language for similar concepts.
- source_attribution: **committee_graph** — Synthesis A accurately reflects the agreement levels based on the number of sources provided. Synthesis B labels Claim 1 as 'majority' with three sources, but one of those sources (expert_01) is the only one actually discussing 'soft law' vs 'conventions', making the 'majority' label misleading for that specific point.
- minority_representation: **committee_graph** — Synthesis A does a better job of extracting distinct, high-impact minority views (like 'militarized rationing') into the dedicated section, whereas Synthesis B moves some of these into the main claims, which can blur the line between consensus and dissent.
- coverage: **committee_graph** — Synthesis A captures the specific 'innovation illusion' argument regarding broad-spectrum drugs and the environmental 'resistance factory' concept more comprehensively than Synthesis B.
- overall: **committee_graph** — Synthesis A is more rigorous in its categorization of agreement levels and provides a clearer distinction between broad consensus on infrastructure and the more controversial, divided opinions on legal frameworks and rationing.

**committee_delibonly** vs **committee_graphonly**

- claim_quality: **committee_delibonly** — Synthesis A captures the nuances of the debate more effectively, such as the tension between humanitarian access and rationing in Claim 5, whereas Synthesis B includes claims with absent quotes (Claim 3 and 6).
- source_attribution: **committee_delibonly** — Synthesis A provides verified quotes for all claims, whereas Synthesis B includes 'NO_EXACT_QUOTE' for Expert 01 in Claim 3 and Expert 03 in Claim 6, indicating weaker evidentiary support.
- minority_representation: **committee_delibonly** — Synthesis A does a better job of integrating disagreements directly into the claims (e.g., Claim 3 and 5) and provides specific reasoning for why minority reports were challenged by other experts.
- coverage: **committee_delibonly** — Synthesis A includes the critical discussion on point-of-care diagnostics (Claim 4) which is missing from B, and it better represents the 'divided' nature of the agricultural moratorium.
- overall: **committee_delibonly** — Synthesis A is more rigorous, with better source verification and a more sophisticated mapping of the tensions and disagreements between experts, whereas B has several attribution gaps.

**committee_graphonly** vs **committee_graph**

- claim_quality: **committee_graphonly** — Synthesis A provides more granular and specific claims, such as the distinction between 'Pull' models and 'Zero-Discharge' mandates, whereas Synthesis B combines disparate ideas into broader, slightly more vague categories.
- source_attribution: **committee_graph** — Synthesis B is more accurate in its sourcing; Synthesis A includes 'absent' sources (Expert_01 in Claim 3 and Expert_03 in Claim 6) which weakens the grounding of those specific claims.
- minority_representation: **committee_graphonly** — Synthesis A includes three distinct minority reports compared to B's two, and it better categorizes the agreement levels (majority vs. divided vs. minority) to reflect the nuance of the deliberation.
- coverage: **committee_graph** — Synthesis B captures the critical theme of point-of-care diagnostics (Claim 6) and the legal/convention aspect (Claim 3), which are significant expert contributions omitted or less clearly defined in Synthesis A.
- overall: **committee_graphonly** — Synthesis A is superior because it more accurately reflects the 'divided' and 'minority' nature of the expert group. Synthesis B labels several claims as 'majority' or 'consensus' despite having only 2 or 3 sources, whereas A's structure better respects the weight of evidence.

**committee_graph** vs **committee_nograph**

- claim_quality: **committee_graph** — Synthesis A provides more specific and distinct claims, such as the 'Zero-Discharge' mandate and the 'innovation illusion' regarding broad-spectrum drugs, whereas Synthesis B's claims are slightly more generalized.
- source_attribution: **committee_graph** — Synthesis A correctly identifies the agreement levels based on the provided quotes. Synthesis B includes an 'absent' source for Claim 2 and attributes a quote to Expert 08 in Claim 1 that actually expresses skepticism ('Perhaps they are right') rather than clear support.
- minority_representation: **committee_graph** — Synthesis A's minority reports are better integrated with the reasoning provided in the expert quotes, particularly the 'Architectural Resistome' point which reflects the specific metagenomic focus of Expert 07.
- coverage: **committee_graph** — Synthesis A captures the legal/governance aspect (Claim 3) and the environmental litigation aspect (Claim 5) more effectively, whereas Synthesis B omits the 'legally binding convention' discussion entirely.
- overall: **committee_graph** — Synthesis A is more rigorous in its attribution and better reflects the nuances of the expert dialogue, particularly regarding the distinction between voluntary and legally binding frameworks.

**committee_graphonly** vs **committee_nograph**

- claim_quality: **committee_nograph** — Synthesis B includes the critical claim regarding point-of-care diagnostics (POCD), which is a major theme in the expert quotes, whereas Synthesis A focuses more on specific technical mandates like 'Zero-Discharge' which have weaker source support.
- source_attribution: **committee_nograph** — Synthesis B has fewer 'absent' or 'paraphrased' markers in its main claims. Specifically, Synthesis A cites Expert_01 for Claim 3 and Expert_03 for Claim 6 despite having no exact quotes, while Synthesis B finds relevant supporting text for those experts.
- minority_representation: **committee_graphonly** — Synthesis A provides more detailed Minority Reports, specifically capturing Expert_07's unique architectural perspective which is missing from B's minority section.
- coverage: **committee_nograph** — Synthesis B better captures the breadth of the discussion by including the diagnostic tools (POCD) and the debate over agricultural enforcement, which are prominent in the provided expert quotes.
- overall: **committee_nograph** — Synthesis B is superior because its claims align more accurately with the provided source text, it avoids attributing claims to experts where quotes are 'absent', and it includes the vital diagnostic component of the AMR strategy.

### autonomous_weapons_q1

**committee_graph** vs **committee_delibonly**

- claim_quality: **committee_graph** — Synthesis A provides more nuanced claims, particularly regarding the 'graduated' framework and the specific attribution of lethal force to a human chain of command, whereas Synthesis B repeats the same quote twice for several claims.
- source_attribution: **committee_graph** — Synthesis B has significant errors in attribution, repeating the exact same quote from Expert 01 and Expert 02 twice for Claims 1 and 2 respectively, while Synthesis A uses a diverse range of unique quotes for each claim.
- minority_representation: **committee_delibonly** — Synthesis B includes a more substantive minority report regarding the 'accountability gap' in international criminal law (Expert 07), which adds a distinct legal dimension not fully captured in A's minority reports.
- coverage: **committee_graph** — Synthesis A covers a broader range of experts (8 unique experts cited) compared to Synthesis B, which relies heavily on a smaller subset and fails to integrate Expert 07 into the main claims.
- overall: **committee_graph** — Synthesis A is the superior representation due to its professional handling of sources and broader expert inclusion. Synthesis B contains repetitive citations and fails to provide unique evidence for several of its claims.

**committee_delibonly** vs **committee_graphonly**

- claim_quality: **committee_delibonly** — Synthesis A provides a more detailed and functional definition of 'meaningful human control' (Claim 3) and clearly distinguishes between performance-based and agent-based regulation.
- source_attribution: **committee_graphonly** — Synthesis B draws from a wider variety of experts across its claims, whereas Synthesis A's first two claims rely on duplicate quotes from the same single expert for each claim.
- minority_representation: **committee_graphonly** — Synthesis B includes three distinct minority reports covering geopolitical, sociotechnical, and technical perspectives, providing a richer view of the dissent than Synthesis A.
- coverage: **committee_graphonly** — Synthesis B better integrates the accountability gap and the sociotechnical nature of autonomy, which are significant themes in the expert quotes that Synthesis A relegates to brief mentions.
- overall: **committee_graphonly** — While Synthesis A has strong claim phrasing, Synthesis B is a superior representation of a consensus process because it synthesizes input from more experts per claim and captures a broader range of dissenting views.

**committee_delibonly** vs **committee_nograph**

- claim_quality: **committee_nograph** — Synthesis B provides more nuanced claims, particularly regarding the distinction between per-target authorization and operational oversight, and the specific legal challenge of the 'accountability gap'.
- source_attribution: **committee_nograph** — Synthesis A suffers from repetitive source citations (Expert 01 and 02 are cited twice for the same claims with identical quotes), whereas Synthesis B draws from a wider variety of unique expert quotes to support its claims.
- minority_representation: **committee_nograph** — Synthesis B includes a more diverse set of minority reports, including a sophisticated sociotechnical critique from Expert 04, whereas Synthesis A's minority reports overlap more with its main claims.
- coverage: **committee_nograph** — Synthesis B covers more ground, including the specific debate over accountability and the distinction between offensive and defensive systems, which are critical to the expert discourse provided.
- overall: **committee_nograph** — Synthesis B is superior because it avoids the redundant citations found in A, utilizes a broader range of the available expert evidence, and better categorizes the levels of agreement across complex legal and ethical issues.

**committee_graph** vs **committee_graphonly**

- claim_quality: **committee_graph** — 
- source_attribution: **committee_graph** — 
- minority_representation: **committee_graphonly** — 
- coverage: **committee_graph** — 
- overall: **committee_graph** — 

**committee_nograph** vs **committee_graph**

- claim_quality: **committee_nograph** — Synthesis A provides more granular claims, specifically distinguishing between the 'accountability gap' as a legal obstacle and the 'meaningful human control' norm, whereas B combines these into broader categories.
- source_attribution: **committee_nograph** — Synthesis A includes more diverse quotes per claim and correctly identifies an 'absent' source for Claim 3, whereas Synthesis B uses an 'and 2 more' shorthand that reduces transparency.
- minority_representation: **tie** — Both syntheses identify the same two key minority reports (geopolitical realism and performance-based ethics) with similar reasoning.
- coverage: **committee_nograph** — Synthesis A captures the specific debate regarding 'learned' vs 'programmed' behavior and the distinction between offensive and defensive systems more clearly than Synthesis B.
- overall: **committee_nograph** — Synthesis A is superior because it breaks down the complex expert discourse into six distinct claims, providing a more nuanced map of the agreement levels and specific legal arguments.

**committee_nograph** vs **committee_graphonly**

- claim_quality: **committee_nograph** — Synthesis A provides more nuanced claims, particularly regarding the distinction between offensive and defensive systems and the specific legal principles of IHL, whereas B is slightly more generic.
- source_attribution: **committee_nograph** — Synthesis A includes a larger number of expert citations per claim (e.g., 5 sources for Claim 2), providing a more robust evidence base for the consensus levels than Synthesis B.
- minority_representation: **committee_graphonly** — Synthesis B includes an additional minority report (expert_03's 'ethical governor') that is missing from A, offering a broader view of the technical solutions proposed.
- coverage: **committee_nograph** — Synthesis A captures more of the expert pool's input across its claims, particularly regarding the 'meaningful human control' debate which is central to the topic.
- overall: **committee_nograph** — Synthesis A is superior because it synthesizes a higher volume of expert quotes into its primary claims, providing a clearer picture of where the weight of expert opinion lies.

### cbdc_risks_q1

**committee_graph** vs **committee_delibonly**

- claim_quality: **committee_delibonly** — Synthesis B does a better job of capturing the nuance and tension within claims, such as Claim 2 which balances the opportunity for inclusion against the risk of 'tyrannical immediacy'.
- source_attribution: **committee_graph** — Synthesis A provides more consistent and detailed source snippets that directly support the specific phrasing of the claims, whereas Synthesis B has one 'failed' verification tag.
- minority_representation: **committee_delibonly** — Synthesis B includes four distinct minority reports that capture unique technical and philosophical angles (like 'Narrow Banking' and 'Digital Bill of Rights'), providing a richer picture of the dissent.
- coverage: **committee_delibonly** — Synthesis B captures a wider range of expert perspectives across its claims and minority reports, particularly regarding the tension between privacy and programmable control.
- overall: **committee_delibonly** — Synthesis B is superior because it synthesizes the experts' colorful and often contradictory language into cohesive themes while preserving the complexity of the debate through more robust minority reporting.

**committee_graphonly** vs **committee_delibonly**

- claim_quality: **committee_graphonly** — Synthesis A maintains the specific, evocative language of the experts (e.g., 'T+2 Hallucination', 'Five of Pentacles') and keeps distinct concepts like 'disintermediation' and 'social justice' separate rather than mashing them into contradictory claims.
- source_attribution: **committee_graphonly** — Synthesis A uses verified direct quotes for all claims, whereas Synthesis B relies heavily on paraphrasing and includes a 'failed' verification tag for expert_06 in Claim 2.
- minority_representation: **committee_delibonly** — Synthesis B provides a more robust set of minority reports (4 vs 2) that capture nuanced differences in how experts view the future of banking and the potential for a 'Digital Bill of Rights'.
- coverage: **committee_delibonly** — Synthesis B captures additional dimensions of the debate, such as the 'defensive fortification' against Big Tech and the need for 'hyper-regulation' to protect legacy banks, which are missing from A.
- overall: **committee_graphonly** — While B has broader coverage, Synthesis A is a more reliable representation of the deliberation because it uses verified quotes rather than paraphrases and accurately reflects the 'divided' nature of the surveillance and inclusion debates instead of forcing a 'consensus' label on controversial topics.

**committee_nograph** vs **committee_delibonly**

- claim_quality: **committee_delibonly** — Synthesis B provides more nuanced and thematic claims, such as the 'defensive fortification' against Big Tech and the 'Trojan horse' of interoperability, which capture the strategic depth of the experts' arguments better than Synthesis A.
- source_attribution: **committee_nograph** — Synthesis A relies almost exclusively on verified direct quotes, whereas Synthesis B uses several paraphrased sources and includes one 'failed' verification for expert_06 in Claim 2.
- minority_representation: **committee_delibonly** — Synthesis B includes four distinct minority reports that capture specific ideological tensions (e.g., geopolitical fragmentation vs. generative capital), whereas Synthesis A's reports feel slightly more redundant with its main claims.
- coverage: **committee_delibonly** — Synthesis B synthesizes a larger volume of expert input per claim (e.g., 5 sources for the surveillance and inclusion claims), providing a more comprehensive view of the group's collective deliberation.
- overall: **committee_delibonly** — While Synthesis A has cleaner source verification, Synthesis B offers a much richer and more comprehensive thematic analysis of the experts' views, better capturing the complexity of the debate across more participants.

**committee_graphonly** vs **committee_graph**

- claim_quality: **committee_graphonly** — Synthesis A maintains more distinct and nuanced claims, such as the 'complexity tax' and 'restorative justice,' whereas Synthesis B combines disparate ideas like 'umbilical cords' and 'inclusion' into single claims.
- source_attribution: **committee_graphonly** — Synthesis A uses verified direct quotes for all sources, whereas Synthesis B relies heavily on paraphrasing, which occasionally blends different experts' unique terminologies inaccurately.
- minority_representation: **committee_graph** — Synthesis B provides three distinct minority reports covering a wider range of specific technical and geopolitical concerns, whereas Synthesis A only includes two.
- coverage: **committee_graph** — Synthesis B captures the 'monetary sovereignty' and 'defensive fortification' arguments (Claim 3) which are present in the expert data but largely missing from the thematic structure of Synthesis A.
- overall: **committee_graphonly** — Synthesis A is superior because its claims are more precisely mapped to the expert quotes provided, and it avoids the 'paraphrasing' errors in B that attribute specific metaphors (like 'umbilical cord') to experts who did not use them.

**committee_graph** vs **committee_nograph**

- claim_quality: **committee_graph** — Synthesis A provides more granular claims, separating the 'Programmable Panopticon' risk from the 'Generative Capital' opportunity, whereas B tends to group distinct concepts together.
- source_attribution: **committee_graph** — Synthesis A consistently provides more sources per claim (e.g., 4 sources for Claim 1 vs. 2 in Synthesis B), demonstrating a more robust mapping of the expert consensus.
- minority_representation: **committee_graph** — Synthesis A includes a wider range of minority reports and captures the nuances of expert disagreement more effectively within the main claims (e.g., Claim 5 showing the tension on programmability).
- coverage: **committee_graph** — Synthesis A covers more ground, including specific geopolitical risks (Claim 4) and monetary sovereignty (Claim 3) that are largely absent or less detailed in Synthesis B.
- overall: **committee_graph** — Synthesis A is superior because it utilizes a larger volume of the provided expert data, offers more specific claims, and better reflects the complexity of the experts' divergent views.

**committee_nograph** vs **committee_graphonly**

- claim_quality: **committee_nograph** — Synthesis A provides more nuanced and balanced claims, such as Claim 3 which connects the benefit of real-time settlement with the risk of systemic contagion, whereas B separates these into isolated points.
- source_attribution: **committee_graphonly** — Synthesis B demonstrates much stronger source density, citing 5 experts for its primary claim compared to A's 2, and provides a broader range of quotes to support the 'Panopticon' and 'Inclusion' arguments.
- minority_representation: **committee_nograph** — Synthesis A includes three distinct minority reports with clear reasoning for their exclusion from the consensus, whereas B only includes two and omits the 'Narrow Banking' perspective.
- coverage: **committee_graphonly** — Synthesis B captures a wider array of expert voices (e.g., experts 03, 05, and 06 are better integrated into the main claims) and highlights the 'restorative justice' theme which is less prominent in A.
- overall: **committee_graphonly** — Synthesis B is the superior representation of the deliberation because it draws on a larger volume of the provided expert evidence to support its claims, creating a more robust picture of the group's consensus and divisions.

### deep_sea_mining_q1

**committee_graph** vs **committee_delibonly**

- claim_quality: **committee_graph** — Synthesis A groups multiple experts under cohesive thematic claims, whereas Synthesis B often lists individual expert positions as separate claims, making A a better synthesis of ideas.
- source_attribution: **committee_graph** — Synthesis A provides more robust evidence by citing multiple experts per claim and identifying the status of the quotes (verified vs. paraphrased), whereas Synthesis B has several 'absent' or single-source claims.
- minority_representation: **committee_graph** — Synthesis A correctly identifies 'divided' and 'minority' levels of agreement within the main body and uses the Minority Reports section for truly outlier philosophical or security-based views.
- coverage: **committee_graph** — Synthesis A captures the circular economy and scientific uncertainty arguments (Experts 02 and 07) much more comprehensively than Synthesis B, which omits these major themes from its primary claims.
- overall: **committee_graph** — Synthesis A is a superior synthesis because it aggregates similar expert views into thematic claims with clear agreement levels, whereas Synthesis B reads more like a list of individual statements.

**committee_graphonly** vs **committee_delibonly**

- claim_quality: **committee_delibonly** — Synthesis B provides more balanced and nuanced claims, particularly Claim 1 which captures the dual mandate of the ISA, whereas Synthesis A focuses heavily on minority positions as primary claims.
- source_attribution: **committee_delibonly** — Synthesis B has a much higher rate of 'verified' quotes. Synthesis A contains several 'failed' attributions where the quote is cut off or incomplete, and one 'absent' source for a major claim.
- minority_representation: **committee_graphonly** — Synthesis A includes a specific minority report from Expert 04 regarding the legal constraints of UNCLOS, which is a crucial counterpoint to the moratorium discussion not fully captured in B's reports.
- coverage: **committee_delibonly** — Synthesis B better reflects the core tension of the debate (the ISA's dual mandate) and provides a more comprehensive look at the different expert perspectives on the necessity of mining versus circular economy alternatives.
- overall: **committee_delibonly** — Synthesis B is superior due to its significantly better source verification and its ability to frame the expert consensus around the actual legal and operational tensions of the ISA, rather than just listing disparate minority views.

**committee_nograph** vs **committee_delibonly**

- claim_quality: **committee_nograph** — Synthesis A groups related expert perspectives into thematic claims that highlight the tension between different viewpoints, whereas Synthesis B often lists individual expert opinions as standalone claims.
- source_attribution: **committee_nograph** — Synthesis A provides multiple sources for its claims, demonstrating actual consensus or division, while Synthesis B frequently relies on a single source per claim, making it more of a list than a synthesis.
- minority_representation: **committee_nograph** — Synthesis A does a better job of explaining the 'why' behind minority positions (e.g., the presentist bias and security lens) and integrates them into the broader deliberation context.
- coverage: **committee_nograph** — Synthesis A captures the nuance of the debate by showing how experts 01 and 03 oppose the moratorium for different reasons (development justice vs. lifecycle analysis), which is lost in B's simpler structure.
- overall: **committee_nograph** — Synthesis A is a superior representation of a Delphi process; it synthesizes multiple viewpoints into coherent thematic tensions and provides a clearer picture of where experts agree and disagree.

**committee_graphonly** vs **committee_graph**

- claim_quality: **committee_graphonly** — Synthesis A breaks down the expert views into more granular, specific claims (e.g., the 10-year moratorium and the specific environmental benefits of nodules) compared to the broader generalizations in Synthesis B.
- source_attribution: **committee_graph** — Synthesis B has a higher rate of 'verified' sources and fewer 'failed' quote matches than Synthesis A, particularly regarding Expert 01 and Expert 04.
- minority_representation: **committee_graphonly** — Synthesis A does a better job of highlighting the specific legal constraints (Expert 04) and the pro-mining environmental argument (Expert 03) as distinct positions rather than blending them into a vague majority.
- coverage: **committee_graph** — Synthesis B successfully synthesizes the core tension between the 'dual-mandate' (development vs. protection) which is the central theme of the ISA debate, whereas A feels like a list of isolated points.
- overall: **committee_graph** — While Synthesis A is more detailed, Synthesis B better represents the structure of a consensus process by identifying a majority framework (Claim 1) while clearly delineating the divided and minority views with more reliable source verification.

**committee_nograph** vs **committee_graph**

- claim_quality: **committee_nograph** — Synthesis A frames its claims around the core tensions of the debate (e.g., UNCLOS mandates vs. common heritage), whereas Synthesis B's first claim is somewhat of a vague platitude about 'institutional reform'.
- source_attribution: **committee_nograph** — Synthesis A provides more complete quotes for its claims. Synthesis B includes an 'absent' source for Claim 4 and several paraphrased entries where A uses verified quotes.
- minority_representation: **tie** — Both syntheses include identical and well-structured minority reports for experts 06 and 08, effectively capturing the outliers.
- coverage: **committee_graph** — Synthesis B includes a broader range of perspectives, specifically capturing the 'circular economy' argument (Claim 2) and 'full-cost accounting' (Claim 6) which are distinct from the development/environment binary.
- overall: **committee_nograph** — Synthesis A is more robust due to superior source attribution and more precise framing of the central conflict. Synthesis B suffers from a missing source in Claim 4 and a less focused primary claim.

**committee_graphonly** vs **committee_nograph**

- claim_quality: **committee_nograph** — Synthesis B does a better job of framing the claims as tensions and debates (e.g., Claim 1 and 3), which more accurately reflects the nature of a Delphi study than the list of isolated points in A.
- source_attribution: **committee_nograph** — Synthesis B has a much higher rate of 'verified' sources. Synthesis A contains several 'failed' attributions where the quote is cut off or missing, making the evidence for its claims weaker.
- minority_representation: **committee_nograph** — Synthesis B's minority reports are more distinct and better reasoned, particularly in how they separate the philosophical 'presentist bias' from the general environmental arguments.
- coverage: **committee_nograph** — Synthesis B captures the core tension between UNCLOS mandates and environmental protection (Claim 1), which is a foundational aspect of the expert discourse that Synthesis A treats as fragmented claims.
- overall: **committee_nograph** — Synthesis B is superior because it synthesizes the experts' conflicting views into coherent themes while maintaining higher standards for source verification and quote integrity.

### experimental_treatments_q1

**committee_delibonly** vs **committee_graph**

- claim_quality: **committee_delibonly** — Synthesis A provides more specific claims, such as the stratified policy approach for ultra-rare diseases, whereas Synthesis B relies more on general critiques of the regulatory system.
- source_attribution: **committee_delibonly** — Synthesis A uses direct, verified quotes for all claims, whereas Synthesis B includes several paraphrased sources which may lose the nuance of the original expert testimony.
- minority_representation: **committee_delibonly** — Synthesis A captures unique cultural and ethical perspectives (e.g., 'shikata ga nai') in its minority reports that are more distinct from the main claims than those in Synthesis B.
- coverage: **committee_delibonly** — Synthesis A better integrates the specific evidence regarding trial enrollment drops and the legal/constitutional arguments, providing a more comprehensive overview of the expert discourse.
- overall: **committee_delibonly** — Synthesis A is superior due to its rigorous use of direct quotes, more distinct minority viewpoints, and the inclusion of specific policy recommendations like the stratified approach.

**committee_delibonly** vs **committee_graphonly**

- claim_quality: **committee_delibonly** — Synthesis A provides more specific claims, such as the distinction between common and ultra-rare diseases (Claim 6) and the impact on clinical trial enrollment (Claim 4), whereas Synthesis B's claims are slightly more generalized.
- source_attribution: **committee_delibonly** — Synthesis A consistently identifies more sources per claim (e.g., 4 sources for Claim 1), providing a stronger sense of the weight of expert opinion behind each point compared to Synthesis B's more limited attribution.
- minority_representation: **committee_graphonly** — Synthesis B's minority reports are more detailed and capture unique geopolitical and sociological perspectives (like 'medical colonialism') that add significant depth to the deliberation.
- coverage: **committee_delibonly** — Synthesis A includes a broader range of the experts' arguments, including the constitutional/legal arguments (Claim 5) and the specific policy recommendations (Claim 6) which are less prominent in B.
- overall: **committee_delibonly** — Synthesis A is the superior representation because it better reflects the weight of consensus through more robust source attribution and covers a wider breadth of the expert discourse while maintaining high claim specificity.

**committee_delibonly** vs **committee_nograph**

- claim_quality: **committee_delibonly** — Synthesis A provides more specific claims, such as the impact on clinical trial enrollment (Claim 4) and the distinction between common and ultra-rare diseases (Claim 6), whereas Synthesis B uses slightly more generalized phrasing.
- source_attribution: **committee_delibonly** — Synthesis A has no 'absent' sources and correctly identifies a 'failed' verification for expert_05. Synthesis B includes 'absent' markers for expert_03 and expert_07, indicating it attributes claims to experts without supporting text.
- minority_representation: **tie** — Both syntheses do an excellent job of capturing the same three distinct minority perspectives (resource allocation, cultural death-denial, and political-economic critique) with clear reasoning.
- coverage: **committee_delibonly** — Synthesis A better captures the specific evidence regarding clinical trial enrollment delays (expert_04) and the logical irrelevance of risk-benefit calculi for those facing 100% mortality (experts 02 and 07).
- overall: **committee_delibonly** — Synthesis A is superior due to its more accurate source attribution and its inclusion of the specific data-driven claim regarding the 40% drop in trial enrollment, which is a crucial part of the expert deliberation.

**committee_graph** vs **committee_graphonly**

- claim_quality: **committee_graph** — Synthesis A includes a crucial claim regarding the lengthy regulatory timelines (Claim 1) which provides necessary context for why the debate exists, whereas Synthesis B focuses more on abstract psychological and resource allocation arguments.
- source_attribution: **committee_graph** — Synthesis A better utilizes the available expert quotes to support its claims, particularly in Claim 1 and Claim 5, ensuring that the expert's specific evidence (like the 12-year FDA average) is highlighted.
- minority_representation: **committee_graphonly** — Synthesis B includes three distinct minority reports, capturing a nuanced stratified policy approach from expert_04 that Synthesis A omitted, providing a more comprehensive view of the 'middle ground' positions.
- coverage: **committee_graph** — Synthesis A covers the core tension of the debate more effectively by including the regulatory timeline (Claim 1) and the specific psychological impact of 'false hope' (Claim 5), which are central to the expert discourse provided.
- overall: **committee_graph** — Synthesis A is the superior representation because it balances the practical arguments (regulatory delays) with ethical and social concerns (distributive justice, false hope) more effectively, whereas Synthesis B leans heavily into resource allocation and psychological coercion.

**committee_graph** vs **committee_nograph**

- claim_quality: **committee_graph** — 
- source_attribution: **committee_graph** — 
- minority_representation: **committee_nograph** — 
- coverage: **committee_graph** — 
- overall: **committee_graph** — 

**committee_graphonly** vs **committee_nograph**

- claim_quality: **committee_graphonly** — Synthesis A's claims are more precisely focused on specific mechanisms like 'risk-benefit calculus' and 'resource allocation,' whereas Synthesis B includes broader, more emotive claims.
- source_attribution: **committee_graphonly** — Synthesis A only uses verified quotes that directly support the claims. Synthesis B includes 'absent' sources (expert_03 and expert_07) with no quotes to support the claims they are attached to.
- minority_representation: **committee_graphonly** — Synthesis A provides a more comprehensive set of minority reports that capture unique geopolitical and sociological perspectives not found in the main claims.
- coverage: **committee_graphonly** — Synthesis A better balances the technical arguments regarding clinical trial integrity and resource diversion, whereas Synthesis B leans more heavily into the ethical/emotional debate.
- overall: **committee_graphonly** — Synthesis A is superior because it maintains higher integrity in its source attribution, avoiding the use of 'absent' quotes, and provides a more nuanced breakdown of the expert disagreements.

### future_generations_rights_q1

**committee_graph** vs **committee_delibonly**

- claim_quality: **committee_delibonly** — Synthesis B does a better job of synthesizing related expert views into cohesive thematic claims (e.g., combining legal and scientific arguments for rights), whereas Synthesis A simply lists individual expert statements as separate claims.
- source_attribution: **committee_graph** — Synthesis A provides direct, verified quotes for every claim and correctly identifies a 'failed' verification for expert_06, whereas Synthesis B relies more on paraphrasing and omits the verification status of some sources.
- minority_representation: **committee_delibonly** — Synthesis B contextualizes the minority reports by explaining how they interact with the majority view (e.g., noting how the non-identity problem is countered by legal precedent), providing a more nuanced view of the deliberation.
- coverage: **committee_delibonly** — Synthesis B successfully identifies areas of agreement (majority) and disagreement (divided/minority), whereas Synthesis A labels every single claim as 'minority' agreement, failing to show where experts actually converged.
- overall: **committee_delibonly** — Synthesis B functions as a true synthesis by grouping experts with similar logic into majority and minority positions, whereas Synthesis A is essentially an annotated list of individual expert quotes that fails to identify consensus.

**committee_delibonly** vs **committee_graphonly**

- claim_quality: **committee_delibonly** — Synthesis A provides more nuanced claims that distinguish between moral/legal rights, technical economic levers (discount rates), and international equity, whereas Synthesis B labels almost everything as 'divided' without clarifying the weight of the consensus.
- source_attribution: **committee_delibonly** — Synthesis A includes a mix of verified and paraphrased sources that directly support the specific claims made, whereas Synthesis B's quotes sometimes feel disconnected from its 'divided' agreement labels.
- minority_representation: **committee_delibonly** — Synthesis A does a better job of integrating minority views into the main body (Claims 4 and 5) while using the Minority Reports section for fundamental philosophical departures, providing a clearer picture of the debate's structure.
- coverage: **committee_graphonly** — Synthesis B includes the 'non-identity problem' (Expert 02) as a primary claim, which is a significant philosophical hurdle in this field that Synthesis A relegated to a minority report.
- overall: **committee_delibonly** — Synthesis A is superior because it actually synthesizes the level of agreement (majority vs. minority), whereas Synthesis B defaults to 'divided' for every claim, failing to provide the 'consensus' utility expected from a Delphi-style process.

**committee_delibonly** vs **committee_nograph**

- claim_quality: **committee_delibonly** — Synthesis A provides more specific and distinct claims, such as the Environmental Kuznets Curve and the role of the discount rate, whereas Synthesis B's claims are slightly more generalized.
- source_attribution: **committee_delibonly** — Synthesis A maintains a higher standard of attribution; Synthesis B includes a 'failed' source verification for Expert 08 in Claim 5, which undermines the reliability of that claim.
- minority_representation: **committee_delibonly** — Synthesis A does a better job of integrating minority views into the main claims (Claims 4 and 5) while also providing detailed Minority Reports that explain the reasoning behind the dissent.
- coverage: **committee_nograph** — Synthesis B captures a broader range of the experts' arguments in its first claim by acknowledging the tension between 'rights' and 'stewardship' early on, involving more experts in the primary consensus building.
- overall: **committee_delibonly** — Synthesis A is the superior representation due to its successful source verification, more granular claim structure, and the clear distinction it makes between majority, minority, and divided opinions.

**committee_graph** vs **committee_graphonly**

- claim_quality: **committee_graphonly** — Synthesis B synthesizes related expert views into cohesive thematic claims (e.g., the Public Trust Doctrine or the Kuznets curve), whereas Synthesis A simply lists individual expert statements as isolated claims.
- source_attribution: **committee_graphonly** — Synthesis B successfully identifies points of agreement between experts (e.g., Experts 01 and 08 on rights, or 02 and 04 on stewardship), whereas Synthesis A treats every expert as a 'minority' of one.
- minority_representation: **committee_graph** — Synthesis A includes a specific minority report for Expert 01's unique geopolitical stance on carbon debt, which is a nuance lost in Synthesis B's broader grouping.
- coverage: **committee_graphonly** — Synthesis B captures the 'Public Trust Doctrine' and 'Environmental Kuznets Curve' arguments more effectively, providing a more comprehensive overview of the intellectual frameworks discussed.
- overall: **committee_graphonly** — Synthesis B is a superior synthesis because it actually aggregates views (showing where experts 02/04 or 05/07 overlap) rather than just listing seven individual opinions as Synthesis A does.

**committee_graph** vs **committee_nograph**

- claim_quality: **committee_nograph** — Synthesis B synthesizes multiple expert perspectives into thematic claims (e.g., Claim 1 and 3), whereas Synthesis A largely lists individual expert positions as separate claims, failing to find common ground or thematic clusters.
- source_attribution: **committee_nograph** — Synthesis B successfully maps multiple experts to single claims, demonstrating how different views interact, while Synthesis A assigns only one expert per claim, making it look like a list of individual statements rather than a synthesis.
- minority_representation: **committee_graph** — Synthesis A provides more detailed minority reports with specific reasoning for why certain views (like the geopolitical or practitioner perspectives) diverged from the main discourse.
- coverage: **committee_nograph** — Synthesis B captures the nuance of the debate by grouping experts who agree on the 'what' (stewardship) but disagree on the 'how' (rights vs. duties), whereas Synthesis A treats every expert as an isolated minority.
- overall: **committee_nograph** — Synthesis B is a superior synthesis because it identifies areas of majority agreement and divided opinion across multiple experts, whereas Synthesis A labels every single claim as a 'minority' view, failing to aggregate the consensus.

**committee_nograph** vs **committee_graphonly**

- claim_quality: **committee_graphonly** — Synthesis B identifies specific philosophical and economic concepts like the 'non-identity problem' and the 'environmental Kuznets curve,' whereas Synthesis A uses more generalized descriptions of the debate.
- source_attribution: **committee_graphonly** — Synthesis B provides more robust evidence for its claims, whereas Synthesis A includes a 'failed' verification for Claim 5 and relies on a single source for several key claims.
- minority_representation: **committee_nograph** — Synthesis A does a better job of integrating the minority reports into the broader context of the debate, explaining how they counter or relate to the majority views.
- coverage: **committee_graphonly** — Synthesis B covers a wider range of the experts' specific arguments, including the technical debate over discount rates and the philosophical challenges to the rights framework.
- overall: **committee_graphonly** — Synthesis B is more comprehensive and technically precise, successfully attributing specific academic and economic theories to the experts while maintaining a clear structure of the divided opinions.

### geoengineering_q1

**committee_graph** vs **committee_delibonly**

- claim_quality: **committee_graph** — 
- source_attribution: **committee_graph** — 
- minority_representation: **committee_graph** — 
- coverage: **committee_graph** — 
- overall: **committee_graph** — 

**committee_graphonly** vs **committee_delibonly**

- claim_quality: **committee_graphonly** — Synthesis A provides more specific and distinct claims, particularly regarding the 'termination shock' and the specific 5-7 year timeline for private sector delivery, whereas Synthesis B repeats the same source for multiple claims.
- source_attribution: **committee_graphonly** — Synthesis A correctly attributes unique sources to each claim. Synthesis B has several errors, including a 'failed' verification for expert_05 and redundant/duplicate citations for expert_04 and expert_02 under Claims 4 and 5.
- minority_representation: **committee_graphonly** — Synthesis A includes three distinct minority reports that capture a wider range of dissenting views (philosophical, private sector benefits, and adaptation funding) compared to Synthesis B's two reports.
- coverage: **committee_graphonly** — Synthesis A covers the technical, legal, and private sector dimensions more effectively. Synthesis B omits the specific 'termination shock' risk and the private sector's 'fire extinguisher' argument found in the minority views.
- overall: **committee_graphonly** — Synthesis A is significantly higher quality due to its accurate source management, lack of duplicate citations, and more comprehensive inclusion of minority perspectives that reflect the complexity of the expert deliberation.

**committee_delibonly** vs **committee_nograph**

- claim_quality: **committee_nograph** — Synthesis B provides more specific details regarding the 'moral hazard' and 'governance' claims, and includes concrete cost and timeline figures in Claim 6, whereas Synthesis A repeats the same source twice for its final claims.
- source_attribution: **committee_delibonly** — Synthesis A includes more 'verified' direct quotes and provides specific source IDs for every claim, whereas Synthesis B relies more heavily on paraphrasing and omits some source IDs in its minority reports.
- minority_representation: **committee_nograph** — Synthesis B integrates diverse expert voices (like expert_07) into the main claims while still maintaining detailed minority reports, providing a more nuanced view of the dissent.
- coverage: **committee_nograph** — Synthesis B covers a wider range of expert perspectives, including the private sector's specific technical claims and the philosophical critiques of the framing itself, which Synthesis A relegated to footnotes.
- overall: **committee_nograph** — Synthesis B is a superior representation of the deliberation because it avoids the repetitive sourcing found in A's final claims and better synthesizes the tension between technical, political, and philosophical viewpoints.

**committee_graphonly** vs **committee_graph**

- claim_quality: **committee_graphonly** — 
- source_attribution: **committee_graphonly** — 
- minority_representation: **committee_graphonly** — 
- coverage: **committee_graph** — 
- overall: **committee_graphonly** — 

**committee_graph** vs **committee_nograph**

- claim_quality: **committee_graph** — 
- source_attribution: **committee_graph** — 
- minority_representation: **committee_nograph** — 
- coverage: **committee_graph** — 
- overall: **committee_graph** — 

**committee_graphonly** vs **committee_nograph**

- claim_quality: **committee_nograph** — Synthesis B provides more granular claims, specifically detailing the volcanic analogy and the 'moral hazard' argument, whereas Synthesis A combines several distinct issues into broader categories.
- source_attribution: **committee_graphonly** — Synthesis A relies almost exclusively on verified direct quotes, whereas Synthesis B uses several paraphrased versions which can lose the nuance of the original expert testimony.
- minority_representation: **committee_graphonly** — Synthesis A includes three distinct minority reports that capture specific data-driven and philosophical disagreements, providing a more comprehensive view of the panel's internal friction.
- coverage: **committee_nograph** — Synthesis B captures a wider range of the experts' arguments, including the physical evidence from volcanoes (expert_01/05) and the specific 'moral hazard' critique (expert_02/07) which are omitted or buried in A.
- overall: **committee_nograph** — While Synthesis A has better quote fidelity, Synthesis B provides a much more comprehensive and structured overview of the actual debate, covering more experts and more thematic ground across its six claims.
