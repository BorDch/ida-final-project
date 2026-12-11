# SECOM defense speaking notes

**14 December 2026 · Main talk 14:10 · Scheduled slot 15:00 plus 5:00 Q&A**

Times include pointing, slide changes and the speaker handoff. Finish slide 12 at 14:10 to leave 50 seconds of margin. Igor and Boris should rehearse once with the PDF and a visible stopwatch.

| Slide | Proposed speaker | Target | End |
|---:|---|---:|---:|
| 1 | Igor | 0:35 | 0:35 |
| 2 | Igor | 1:00 | 1:35 |
| 3 | Igor | 1:05 | 2:40 |
| 4 | Igor | 1:15 | 3:55 |
| 5 | Igor | 1:20 | 5:15 |
| 6 | Boris | 1:15 | 6:30 |
| 7 | Boris | 1:15 | 7:45 |
| 8 | Boris | 1:10 | 8:55 |
| 9 | Boris | 1:30 | 10:25 |
| 10 | Boris | 1:50 | 12:15 |
| 11 | Boris | 1:05 | 13:20 |
| 12 | Boris | 0:50 | 14:10 |

Default split is 5:15 and 8:55. For a near-even split, Igor also takes slide 6, giving 6:30 and 7:40. The [solo script](solo_igor.md) uses the same slides and timing.

## 1 · Title

*Cue: Look at the audience. Pause briefly after the question.*

Hello. I'm Igor Meleshin, and this is our project with Boris Cherkassov. We looked at semiconductor testing from the point of view of an inspection team. If you can check only a small share of production, which units would you check first? SECOM gives us a way to study that question when sensor readings are incomplete and failures are rare.

## 2 · Ranking and inspection

*Cue: Follow the arrows from the model score to the two decisions.*

The same score can support two decisions. With a cutoff, we flag every unit at or above that value. The number of flags can vary sharply. With a ranking, we choose how many units we have time to review and work down the list. That makes the ordering useful even if the default cutoff flags nobody. Our main score is average precision, or AP. It rewards putting failures early in the ranking, when fewer passing units have been reviewed. Later we'll show what that means in counts at three review budgets.

## 3 · Dataset and EDA

*Cue: Point to the three counts, then to the missingness distribution and the monthly panel.*

The dataset has 1,567 units, 590 numeric sensor columns and 104 failed units. Timestamps are separate. On the development partition, only 4.58 percent of all sensor cells are missing, but every unit has at least one missing reading. The left panel shows that most incomplete sensors have relatively few gaps, alongside a small group with much more missing data. The right panel shows groups of sensors that go missing together, with different patterns across months. These patterns are useful for describing the data. The anonymous sensor columns leave the physical cause of the missingness open.

## 4 · Evaluation design

*Cue: Trace development to exploratory CV and the nested branch. Then point from Freeze E02 to the holdout.*

We saved a stratified split before the comparisons. There were 1,253 development units and 314 reserved units. In each development fold, the imputer, scaler, filter or feature selector learned only from the training part. For the restricted nested evaluation, three inner folds selected a configuration and the outer fold evaluated that choice. The shortlist itself came from earlier development work, so that estimate is conditional on the candidates we chose to consider. Separately, we fixed one workflow and its review policies, fitted it once on all development rows, and scored the reserved sample once.

## 5 · Imputation

*Cue: Compare the median and donor-assisted rows in both panels. Explain the dots before reading the means.*

We compared four ways of handling gaps on the same folds with the classifier fixed. There was median imputation, median with missingness indicators, scaled five-neighbor imputation across the matrix, and my donor-assisted method. In that last method, a second sensor can supply a value if the pair agreed exactly on its shared, varying training readings. We then use scaled five-neighbor imputation where the original training missingness is high, with a median fallback. The dots are individual folds and the diamonds are means. For ExtraTrees the median reference averaged 0.2223, compared with 0.1978 for the donor-assisted method. Indicators helped the logistic model slightly. Downstream ranking depends on the classifier and on the information the imputation preserves.

*Default handoff:* Boris will take us through what happened when we reduced the features and then changed the validation partitions.

## 6 · PCA

*Cue: Point to the course-rule names, then compare the full-feature point with the 95% row.*

We fixed logistic regression and changed its input. Kaiser keeps components above the mean variance share. Broken Stick compares ordered shares with those of a randomly divided unit length and stops at the first shortfall. The condition-number rule retains eigenvalues at least one tenth of the largest. We also tried the course elbow and the cumulative 95 percent rule. All five lowered mean AP relative to the full active feature set. Even the closest PCA result was 0.1485 versus 0.1628. PCA orders directions by variance. A direction that carries little overall variance can still help distinguish a rare failure.

*Near-even handoff if Igor presents slide 6:* Boris will show how the classifiers compared and what we saw on the final holdout.

## 7 · Classifiers and the one-sensor control

*Cue: Start at the single-sensor row, then scan down the tree families.*

This table gives the five-fold exploratory means. It includes logistic regression, histogram gradient boosting, random forest and ExtraTrees. The one-sensor logistic model helps put those results into perspective. In each fold we used the training labels to find the largest ANOVA F score after preprocessing. Sensor 103 was selected all five times. Its mean AP was 0.1823, above the all-feature logistic result and below the tree ensembles shown here. The passes and failures in the validation fold played no part in choosing that sensor. The ExtraTrees lead in this table is a result of this particular screen, which matters on the next slide.

## 8 · Model-selection sensitivity

*Cue: Read panel A first. Then compare the connected pairs in panel B.*

In the exploratory folds, the 500-tree configuration, E05, had higher mean AP than the 200-tree E02. We then compared the same two configurations under a different partition of the development set. In the right panel, E02 had higher AP in all five matched pairs. Each line connects models evaluated on the same validation rows within that panel. This reversal tells us the choice was sensitive to the partition. E02 was competitive and used fewer trees, so we froze it for the final test. The panels show two development partitions. The separate earlier-to-later analysis is in the report.

## 9 · Frozen holdout

*Cue: Point to the dashed prevalence reference, then to AP and ROC-AUC.*

We kept the exact E02 pipeline from the archived experiment. It imputes with medians, removes constant columns, standardizes the remaining features and fits 200 randomized trees. The reserved sample includes 314 units and 21 failures. The dashed line shows the observed failure prevalence, about 0.067. The holdout AP was 0.2360 and ROC-AUC was 0.7372. For context, the fixed E02 outer-fold mean AP was 0.2228. Those estimates come from different training and evaluation designs, so the small difference is descriptive. The separate nested result measured a selection procedure that could choose a different model in each outer fold. This holdout curve comes from one final fitted E02.

## 10 · Budgets and cutoffs

*Cue: Point to the 10% row first. Give the audience time to read the other rows before moving to the two cutoffs.*

At the ten-percent budget, we would review 32 units. Eight failed and 24 passed, leaving 13 failures outside the review list. If we chose 32 units uniformly at random, each of the 21 failures would have probability 32 over 314 of being selected. That gives 2.14 failures in expectation. At five percent, we find five failures in 16 checks. Moving from ten to twenty percent requires 31 more reviews and finds two additional failures. The cutoff view tells a different part of the story. At the default cutoff there are no flags. The cutoff fixed using E02's development scores finds 17 failures, but it also flags 136 passing units. That trade-off is why we present the budget and cutoff results together.

## 11 · Final recommendation

*Cue: Move from the left column to the three conditions on the right.*

We recommend E02 as a retrospective prioritization reference for SECOM. It can compare review policies at specified capacities and show the associated workload. The reserved split is a sample from the same source with only 21 failures. Before any factory trial we would need to test on future lots, check which sensors are available before the inspection decision, and understand how expensive it is to miss a failure or to inspect a passing unit. Those operating conditions determine whether any particular capacity or cutoff is useful.

## 12 · Close

*Cue: One beat per line. Finish facing the audience.*

The imputation effect depended on the classifier. Median imputation was a strong reference. The five tested PCA rules lowered mean AP for our fixed logistic model. Changing the development partition changed the ExtraTrees ordering, so we froze one workflow and tested it on reserved units. At a ten-percent review budget, the ranking put eight failures in a list of 32 units. That's the result we'd use to frame a retrospective inspection comparison. Thank you.

## Краткая концепция доклада

Цель работы — выяснить, можно ли по неполным показаниям датчиков SECOM упорядочить изделия так, чтобы отказы чаще попадали в начало очереди на проверку. При ограниченном бюджете проверок важно качество ранжирования. Бинарное решение по порогу отвечает на другой вопрос: сколько изделий система отметит при данном пороге.

Во всех сравнениях на данных разработки преобразования обучались только на тренировочной части соответствующего фолда. Мы сравнили четыре способа заполнения пропусков. Метод Игоря использует совпадающие показания датчика-донора, KNN5 для датчиков с высокой долей пропусков и медиану для оставшихся пропусков. Для ExtraTrees простая медиана дала наибольший средний AP. Пять правил PCA не улучшили средний AP фиксированной логистической модели. В том числе проверены критерии Кайзера, ломаной палки и отношения собственных значений 10. Одномерный логистический классификатор выбирал признак только на обучающей части фолда. Во всех пяти случаях выбран датчик 103.

При изменении разбиения данных разработки порядок двух вариантов ExtraTrees поменялся. Для итогового испытания заранее зафиксировали E02 с 200 деревьями и правила проверки. На отложенной выборке из 314 изделий с 21 отказом получены AP 0,2360 и ROC-AUC 0,7372. При проверке 32 изделий с наибольшими оценками обнаружились бы 8 отказов. При равномерном случайном выборе математическое ожидание равно 2,14 отказа. Порог, выбранный на данных разработки, обнаружил 17 отказов, но дополнительно отметил 136 годных изделий.

Рекомендация — использовать E02 как ориентир для ретроспективного сравнения стратегий проверки. Для применения на производстве нужны проспективная проверка, сведения о доступности датчиков к моменту решения и оценка стоимости пропущенных отказов и проверок годных изделий.
