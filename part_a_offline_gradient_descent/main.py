"""Run all steps one after another. Close each figure window to see the next one."""
import step1_function_and_data as s1
import step2_fuzzy_system as s2
import step3_gradient_descent as s3
import step4_learning_rates as s4
import step5_initial_conditions as s5
import step6_validation as s6

for s in (s1, s2, s3, s4, s5, s6):
    s.run()
