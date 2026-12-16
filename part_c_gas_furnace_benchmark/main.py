"""Run all steps of Part C (Box-Jenkins gas furnace) one after another. Close each figure window to see the next one."""
import stepC1_data_analysis as s1
import stepC2_fuzzy_structure as s2
import stepC3_offline_gd as s3
import stepC4_online_rls as s4
import stepC5_comparison as s5

for s in (s1, s2, s3, s4, s5):
    s.run()
