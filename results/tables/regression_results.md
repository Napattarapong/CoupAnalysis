# Regression Results

## Bluff Model

```
                           Logit Regression Results                           
==============================================================================
Dep. Variable:              was_bluff   No. Observations:                  668
Model:                          Logit   Df Residuals:                      666
Method:                           MLE   Df Model:                            1
Date:                Wed, 20 May 2026   Pseudo R-squ.:                0.001681
Time:                        07:27:39   Log-Likelihood:                -43.278
converged:                       True   LL-Null:                       -43.351
Covariance Type:            nonrobust   LLR p-value:                    0.7026
==============================================================================
                 coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------
Intercept     -4.6639      0.765     -6.097      0.000      -6.163      -3.165
S1_weight      0.5553      1.446      0.384      0.701      -2.278       3.389
==============================================================================
```

## Challenge Model

```
                           Logit Regression Results                           
==============================================================================
Dep. Variable:          did_challenge   No. Observations:                  289
Model:                          Logit   Df Residuals:                      285
Method:                           MLE   Df Model:                            3
Date:                Wed, 20 May 2026   Pseudo R-squ.:                 0.01887
Time:                        07:27:39   Log-Likelihood:                -159.18
converged:                       True   LL-Null:                       -162.24
Covariance Type:            nonrobust   LLR p-value:                    0.1058
===================================================================================
                      coef    std err          z      P>|z|      [0.025      0.975]
-----------------------------------------------------------------------------------
Intercept          -0.8033      1.084     -0.741      0.458      -2.927       1.320
S1_weight           1.0725      0.541      1.982      0.047       0.012       2.133
alive_opponents    -0.1347      0.125     -1.075      0.282      -0.380       0.111
actor_coins         0.0596      0.063      0.946      0.344      -0.064       0.183
===================================================================================
```

## Agreement Interaction Model

```
                           Logit Regression Results                           
==============================================================================
Dep. Variable:              was_bluff   No. Observations:                  668
Model:                          Logit   Df Residuals:                      664
Method:                           MLE   Df Model:                            3
Date:                Wed, 20 May 2026   Pseudo R-squ.:                 0.07697
Time:                        07:27:39   Log-Likelihood:                -40.014
converged:                       True   LL-Null:                       -43.351
Covariance Type:            nonrobust   LLR p-value:                   0.08307
====================================================================================
                       coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------------
Intercept           -3.8403      0.772     -4.975      0.000      -5.353      -2.327
S1_weight            0.1285      1.514      0.085      0.932      -2.838       3.095
agreed              -4.3138      3.500     -1.233      0.218     -11.173       2.545
S1_weight:agreed     4.0277      5.229      0.770      0.441      -6.222      14.277
====================================================================================
```

