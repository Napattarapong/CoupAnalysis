# Regression Results

## Bluff Model

```
                           Logit Regression Results                           
==============================================================================
Dep. Variable:              was_bluff   No. Observations:                  441
Model:                          Logit   Df Residuals:                      439
Method:                           MLE   Df Model:                            1
Date:                Wed, 20 May 2026   Pseudo R-squ.:                 0.01979
Time:                        22:48:55   Log-Likelihood:                -148.74
converged:                       True   LL-Null:                       -151.74
Covariance Type:            nonrobust   LLR p-value:                   0.01425
==============================================================================
                 coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------
Intercept     -2.7979      0.343     -8.147      0.000      -3.471      -2.125
S1_weight      1.4854      0.608      2.441      0.015       0.293       2.678
==============================================================================
```

## Challenge Model

```
                           Logit Regression Results                           
==============================================================================
Dep. Variable:          did_challenge   No. Observations:                  315
Model:                          Logit   Df Residuals:                      311
Method:                           MLE   Df Model:                            3
Date:                Wed, 20 May 2026   Pseudo R-squ.:                0.007477
Time:                        22:48:55   Log-Likelihood:                -186.13
converged:                       True   LL-Null:                       -187.53
Covariance Type:            nonrobust   LLR p-value:                    0.4228
===================================================================================
                      coef    std err          z      P>|z|      [0.025      0.975]
-----------------------------------------------------------------------------------
Intercept          -0.6533      0.894     -0.731      0.465      -2.405       1.098
S1_weight          -0.7225      0.486     -1.485      0.137      -1.676       0.231
alive_opponents    -0.0131      0.107     -0.123      0.902      -0.222       0.196
actor_coins         0.0336      0.055      0.611      0.541      -0.074       0.141
===================================================================================
```

## Agreement Interaction Model

```
                           Logit Regression Results                           
==============================================================================
Dep. Variable:              was_bluff   No. Observations:                  441
Model:                          Logit   Df Residuals:                      437
Method:                           MLE   Df Model:                            3
Date:                Wed, 20 May 2026   Pseudo R-squ.:                 0.09032
Time:                        22:48:55   Log-Likelihood:                -138.04
converged:                       True   LL-Null:                       -151.74
Covariance Type:            nonrobust   LLR p-value:                 4.828e-06
====================================================================================
                       coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------------
Intercept           -2.5307      0.416     -6.081      0.000      -3.346      -1.715
S1_weight            1.9123      0.709      2.695      0.007       0.522       3.303
agreed              -0.1979      0.768     -0.258      0.797      -1.703       1.307
S1_weight:agreed    -2.8871      1.667     -1.732      0.083      -6.154       0.379
====================================================================================
```

