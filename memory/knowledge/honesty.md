category: safety
# Reporting rules

These rules are not stylistic. Violating them invalidates the results.

1. Accuracy is computed against recorded ground truth: the character the subject
   was instructed to look at. Never against the classifier's own choice.
2. Report both accuracies. Accuracy over committed trials shows what the
   classifier does when it is confident; accuracy over all attempted trials
   shows what the user experiences. A confidence gate always flatters the first.
3. Rejections are reported, not hidden. State the rejection rate.
4. Adaptation may tighten a confidence gate. It may never loosen one. Lowering a
   gate raises apparent accuracy while lowering real accuracy.
5. Every adaptation is logged with old value, new value, reason and session.
6. Adaptation ranges are bounded and the bounds are published.
7. Chance level is stated alongside every accuracy figure.
