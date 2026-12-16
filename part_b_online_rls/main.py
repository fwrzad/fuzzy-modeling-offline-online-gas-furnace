"""Run all steps of Part B one after another. Close each figure window to see the next one."""
import stepB1_function_and_data as s1
import stepB2_fuzzy_system as s2
import stepB3_rls_clean as s3
import stepB4_covariance_P as s4
import stepB5_noisy_data as s5
import stepB6_validation as s6

for s in (s1, s2, s3, s4, s5, s6):
    s.run()
