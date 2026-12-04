#############################################################
#------------------------Q0-----------------------------
#############################################################
#Importing Libraries
library(haven)
library(readxl)
library(broom)
library(tidyr)
library(ggplot2)
library(glmnet)
library(caret)
library(readr)
library(pROC)
library(doParallel)
library(MASS)
library(gtsummary)
library(reshape2)
library(calibrate)
library(CalibrationCurves)
library(dplyr)
library(flextable)

#############################################################
#------------------------Q1-----------------------------
#############################################################
data <- read_excel("~/Desktop/ASMHI/Prediction Modelling/Assessment/imp_TBI.xlsx")
data_us <- data[data$trial==75, ]
data_int <- data[data$trial==74, ]

#Generate table 1 using gtsummary package
table1_us <- tbl_summary(data = data_us)

table1_us

table1_int <- tbl_summary(data = data_int)

table1_int

#Join the tables to be exported

merged_table <- tbl_merge(
  tbls = list(table1_us, table1_int),
  tab_spanner = c("**Trial 74**", "**Trial 75**")
)

##################export####################
flex_merged_table <- as_flex_table(merged_table)
save_as_docx(flex_merged_table, path = "~/Desktop/ASMHI/Prediction Modelling/Assessment/Attachments/Q1_Table1.docx")
#######################################

#############################################################
#------------------------Q2-----------------------------
#############################################################

library(pmsampsize)

#-------------------List Essential input arguments----------------
Target_R_squared <- 0.2 #pre-set by the question
type_of_analysis_train <- "b" #for binary outcome 
Number_of_candidate_parameters <- 19 #16 variables, 19 after 'cause' dummy coded into 4 variables, 17 after LASSO selection ('cause6' and 'd.syst' eliminated)
prevalence_train <- 0.38 # the % of d.fav = 1 (favourable) in the data

#------------------Calculate Size------------------
training_sample_size <- pmsampsize(type = type_of_analysis_train, prevalence = prevalence_train, csrsquared = Target_R_squared, parameters = Number_of_candidate_parameters)

training_sample_size

#############################################################
#------------------------Q3-----------------------------
#############################################################

#-------------------Data pre-processing------------
data_us$cause <- as.factor(data_us$cause)

#Splitting dataset into predictor & outcome variables
x_us <- data_us[, 3:18]
y_us <- as.factor(data_us$d.unfav)  #you do need to conver this to factors for classification
levels(y_us) <- c('Favourable', 'Unfavourable') #and assign names for the factor

#------------------Specify training loops-----------------
inner_loop_k = 10
outer_loop_k = 5
inner_loop_rep = 10

#-----------------Start building---------------------
### ---------------Create the folds in the outer loop------------------
set.seed(456)
folds_nestedcv <- createFolds(y_us, list = FALSE, k=outer_loop_k)
table(folds_nestedcv)
dim(x_us[folds_nestedcv==1,])
performance_results = matrix(0,outer_loop_k, 7)
colnames(performance_results) = c("best_lambda", "AUC_internal",
                                  "Accuracy_internal", "Sensitivity_internal", "Specificity_internal", "PPV", "NPV")


### ----------------Outer Loop--------------------------------
for (i in seq(1:outer_loop_k)){
  set.seed(456 + i)   
  
  ##monitor
  print(i)
  ##monitor
  
  # Assigns 1 fold to be the TEST set (unseen data)
  x_test_us = x_us[folds_nestedcv == i, ]
  y_test_us = y_us[folds_nestedcv==i]
  
  # Assigns the remaining folds to be the TRAIN set
  x_train_us = x_us[folds_nestedcv != i , ]
  y_train_us = y_us[folds_nestedcv !=i]
  
  ### ---------------Inner Loop Repetition + fold--------------------------------
  
  #First, because for inner loop cv we are implementing it with caret, we join the training data into 1 dataframe
  traindata_us <-cbind(as.data.frame(y_train_us),x_train_us) 
  
  #Set up training control
  trControl <- trainControl(method = "repeatedcv", # repeated CV 
                            repeats = inner_loop_rep,          # number of repeated CV
                            number = inner_loop_k  ,         # Number of folds
                            summaryFunction = twoClassSummary,  #copute performance (AUC)
                            classProbs = TRUE, #calculate probabilities
                            savePredictions = "all",
                            allowParallel = TRUE,
                            selectionFunction = "best" ) # pick best lambda with AUC
  
  #Set up Grid search for lambda
  Grid = expand.grid(alpha=c(1),   # L1 & L2 mixing parameter
                     lambda=2^seq(4,-10, by=-0.1)) # regularization parameter lambda
  
  cl=makeCluster(4);registerDoParallel(cl)   # using more than one core
  
  cv10 <- train(y_train_us ~ .,             # model formula (. means all features)
                data = traindata_us,         # data.frame containing training set
                method = "glmnet",     # model to use
                metric ="ROC",         # Optimizes AUC
                family="binomial",     # logistic regression
                trControl = trControl, # set training settings
                tuneGrid = Grid)     # set grid of paramameters to test over.
  
  stopCluster(cl)  # stop using cores
  
  
  ### ----------------Generate Prediction/best Lambda for each k of the outer loop-------------
  
  #Get the best value for alpha and lambda
  
  best_alpha <-cv10$bestTune$alpha  # alpha is 1 for lasso
  best_lambda <- cv10$bestTune$lambda
  
  ###monitor
  print(c('best lamdba in', i, 'th outer loop is', cv10$bestTune$lambda))
  ###monitor
  
  #Use cv10, do prediction on 80% of traning data defined in this outer loop (not used)
  
  predict_train <- predict(cv10, newdata = x_train_us, type = "prob") 
  
  #Use cv10, do prediction on the 20% test data defined in this outer loop (internal validation)
  
  predict_test_prob <- predict(cv10, newdata = x_test_us, type = "prob") 
  predict_test_label <- predict(cv10, newdata = x_test_us, type = "raw")

  
  ### ------------------Generate Evaluation Metrics ---------------------- ###
  
  
  #Internal Confusion Matrix and associated scores (internal validation)
  
  cm_test <- confusionMatrix(data = predict_test_label, 
                             reference = y_test_us, 
                             positive = "Unfavourable")
  
  #Training AUC (model prediction on 80% data vs its true label) (not used)
  auc_train <-  roc(traindata_us[,1], (predict_train[,'Unfavourable'])) 
  
  #Internal AUC (model prediction on 20% test data vs its true label)
  
  auc_test <- roc(y_test_us, (predict_test_prob[,'Unfavourable']))
  
  
  ###monitor
  print(c('AUC_test in', i, 'th outer loop is', auc_test$auc[[1]]))
  ###monitor
  
  #save the result
  
  performance_results[i,] = c(best_lambda, auc_test$auc[[1]], cm_test$overall['Accuracy'], cm_test$byClass["Sensitivity"], cm_test$byClass["Specificity"], cm_test$byClass["Pos Pred Value"], cm_test$byClass["Neg Pred Value"])
  
}
  
  
#----------------------Calculate Internal Validation metrics------------------
performance_results

auc_internal_final <- mean(performance_results[, 'AUC_internal'])

accuracy_internal_final <- mean(performance_results[, 'Accuracy_internal'])

sensitivity_internal_final <- mean(performance_results[, 'Sensitivity_internal'])

specificity_internal_final <- mean(performance_results[, 'Specificity_internal'])

PPV_internal_final <- mean(performance_results[, 'PPV'])

NPV_internal_final <- mean(performance_results[, 'NPV'])

#alternative way to do this

means = apply(performance_results, MARGIN = 2, FUN = mean)

means

#-----------------------Train the Final Model--------------------------

#I need to stitch together a dataset that contains my x predictor variables and transformed y variables (train() need to be able to call the exact column names)

data_us_final <- cbind(y_us, x_us)

#Execute repeated cross validation (defined in inner loop above), generate cv10_final object
set.seed(456)

trControl_final <- trainControl(method = "repeatedcv", # repeated CV 
                                repeats = inner_loop_rep,          # number of repeated CV
                                number = inner_loop_k  ,         # Number of folds
                                summaryFunction = twoClassSummary,  #compute performance 
                                classProbs = TRUE, #calculate probabilities
                                savePredictions = "all",
                                allowParallel = TRUE,
                                selectionFunction = "best" ) # pick best lambda with AUC

#Set up Grid search for lambda
Grid_final = expand.grid(alpha=c(1),   # L1 & L2 mixing parameter
                         lambda=2^seq(4,-10, by=-0.1)) # regularization parameter lambda

cl=makeCluster(4);registerDoParallel(cl)   # using more than one core

cv10_final <- train(y_us ~ .,             # model formula (. means all features)
                    data = data_us_final,         # data.frame containing all data
                    method = "glmnet",     # model to use
                    metric ="ROC",         # Optimizes AUC
                    family="binomial",     # logistic regression
                    trControl = trControl_final, # set training settings
                    tuneGrid = Grid_final)     # set grid of paramameters to test over.

stopCluster(cl)  # stop using cores

#------------------------View final model-----------------------------
model_final <- cv10_final$finalModel 
best_lambda_final <- cv10_final$bestTune$lambda
best_lambda_final

#the performance/AUC - log(lambda) plot 
plot(cv10_final, xTrans = log, xlab = 'log(Lambda)', main = 'Performance (AUC) for different lambda values')

#the coefficient - log(lambda) plot
plot(cv10_final$finalModel, xvar = 'lambda', label = T, main = 'Regularization Paths for different lambda values')

#Extract key metrics
get_best_result = function(caret_fit) {
  best = which(rownames(caret_fit$results) == rownames(caret_fit$bestTune))
  best_result = caret_fit$results[best, ]
  rownames(best_result) = NULL
  best_result
}

get_best_result(cv10_final)

#View final coefficient
coefficients_final <- coef(model_final, s = best_lambda_final)

colSums(coefficients_final != 0)

#Plot variable importance plot
plot(varImp(cv10_final, scale = FALSE), top = 10, main = "Variables Importance - Top 10")

#generate a final matrix that shows odds ratio values as well
odds_ratio <- exp(as.vector(coefficients_final))

coefficients_odds_final <- cbind(as.matrix(coefficients_final), odds_ratio)

coefficients_odds_final

#---------------------Calculate apparent validation metrics-------------
predict_full_prob <- predict(cv10_final, newdata = x_us, type = "prob")
predict_full_label <- predict(cv10_final, newdata = x_us, type = "raw")

cm_full <- confusionMatrix(data = predict_full_label, 
                           reference = y_us, 
                           positive = "Unfavourable")

auc_full <- roc(y_us, (predict_full_prob[,'Unfavourable']))

auc_full

#Extract the metrics
auc_apparent <- as.numeric(auc_full$auc)

accuracy_apparent <- as.numeric(cm_full$overall['Accuracy'])

sensitivity_apparent <- as.numeric(cm_full$byClass["Sensitivity"])

specificity_apparent <- as.numeric(cm_full$byClass["Specificity"])

PPV_apparent <- as.numeric(cm_full$byClass["Pos Pred Value"])

NPV_apparent <- as.numeric(cm_full$byClass["Neg Pred Value"])

#Present the final values in a matrix

apparent_metrics <- c(auc_apparent, accuracy_apparent, sensitivity_apparent, specificity_apparent, PPV_apparent, NPV_apparent)

internal_metrics <- c(auc_internal_final, accuracy_internal_final, sensitivity_internal_final, specificity_internal_final, PPV_internal_final, NPV_internal_final)

final_performance_matrix <- cbind(apparent_metrics, internal_metrics)

rownames(final_performance_matrix) <- c('AUC', 'Accuracy', 'Sensitivity', 'Specificity', 'PPV', 'NPV')

final_performance_matrix

#Calculate Optimism Values
Optimism_metrics <- apparent_metrics - internal_metrics

final_performance_matrix <- cbind(final_performance_matrix, Optimism_metrics)

final_performance_matrix

##################Exporting#####################
final_performanc_matrix_export <- as.data.frame(final_performance_matrix)

# 2. Convert to a flextable and format it (e.g., fit to page width)
performance_export <- flextable(final_performanc_matrix_export) |> 
  autofit() |> 
  theme_vanilla() # Adds a clean, academic look

# 3. Save it directly as a Word document
save_as_docx(performance_export, path = "~/Desktop/ASMHI/Prediction Modelling/Assessment/Attachments/Q3_Final_Performance.docx")
##############################################


#############################################################
#------------------------Q4-----------------------------
#############################################################

library(pmvalsampsize)

#--------calculating the "optimism adjusted" c-value-----------
Averaged_AUC_us <- auc_internal_final

#--------calculate the normal distribution of linear predictors--------

s2 = 2*(qnorm(Averaged_AUC_us)^2)

s2

# 1. Set up the simulation parameters
set.seed(456)
n <- 1000000
target_prevalence <- 0.41
target_c_stat <- 0.82

# 2. Simulate the true outcome based on the target prevalence
outcome <- rbinom(n, size = 1, prob = target_prevalence)

# 3. Generate Linear Predictors (LP) based on a guessed mean
# The Stata code author found -4.7 through manual trial and error
guessed_mean_nonevents <- 1.5

# Initialize the LP vector with the non-events distribution for everyone
LP <- rnorm(n, mean = guessed_mean_nonevents, sd = sqrt(s2))

# Replace the LP values specifically for the events group (outcome == 1)
# The mean for events is defined as (non-events mean + s2)
events_idx <- which(outcome == 1)
LP[events_idx] <- rnorm(length(events_idx), mean = guessed_mean_nonevents + s2, sd = sqrt(s2))

# 4. Check if the guessed mean produces the correct overall outcome prevalence
# Convert LP values back to predicted probabilities
P <- exp(LP) / (1 + exp(LP))

# Generate new "test" outcomes based on these probabilities
outcome_test <- rbinom(n, size = 1, prob = P)

# Calculate the observed prevalence in our simulated population
observed_prevalence <- mean(outcome_test)
cat("Observed prevalence with guessed mean:", observed_prevalence)


# 5. Verify the C-statistic
# auc() calculates the Area Under the Curve, which is equivalent to the C-statistic
calculated_c_stat <- auc(outcome, LP)
cat("Verified C-statistic:", calculated_c_stat)

event_normal_distribution <- c(1.5+s2, sqrt(s2))
non_event_normal_distribution <- c(1.5, sqrt(s2))


#----------Input relevant statistics-------------
#type
type_of_analysis_test <- "b"

#C-statistics
c_statistics <- Averaged_AUC_us
c_statistics

#lpbeta
lpnormal <- event_normal_distribution

#prevalence
prevalence_test <- 0.41 #is this us or int

#csciwidth
cs_CI <- 0.2

#cstatciwidth
c_statistics_CI <- 0.1

#oeciwidth
oe_CI <- 0.2 

#-----------Calculate the external validation sample size--------------
test_sample_size <- pmvalsampsize(type = type_of_analysis_test, cstatistic = c_statistics, lpnormal = lpnormal, prevalence = prevalence_test, csciwidth = cs_CI, cstatciwidth = c_statistics_CI, oeciwidth = oe_CI)

test_sample_size

#######Exporting#######
size_data_test <- as.data.frame(test_sample_size$results_table)

size_data_test <- tibble::rownames_to_column(size_data_test, "Criteria")

# 2. Convert to a flextable and format it (e.g., fit to page width)
my_table_test <- flextable(size_data_test) |> 
  autofit() |> 
  theme_vanilla() # Adds a clean, academic look

# 3. Save it directly as a Word document
save_as_docx(my_table_test, path = "~/Desktop/ASMHI/Prediction Modelling/Assessment/Attachments/Q4_Samp_Size.docx")
#######################


#############################################################
#------------------------Q5-----------------------------
#############################################################

#------------Pre-process int data-----------------
data_int$cause <- as.factor(data_int$cause)

x_int <- data_int[, 3:18] 
y_int <- as.factor(data_int$d.unfav) # need to convert factor here binary prediction.
levels(y_int) <- c('Favourable', 'Unfavourable') #assigning (0,1) to 2 respective labels

#-----------Generate Prediction------------------

prob_predict_int <- predict(cv10_final, newdata = x_int, type = "prob")#[, 'Unfavourable'] <<<this is option to be included here, or later

class_predict_int <- predict(cv10_final, newdata = x_int,  type = "raw") 

#check outcome of the prediction
prob_predict_int

class_predict_int

#-----------Generate Evaluation Metrics: Discrimination----------

#Generate Confusion Matrix
conf_matrix_int <- confusionMatrix(data = class_predict_int, 
                                   reference = y_int, 
                                   positive = "Unfavourable")

conf_matrix_int

#Generate ROC/AUC/C-statistics
roc_int <- roc(y_int, prob_predict_int[, 'Unfavourable'], ci = TRUE)

auc_int  <- as.numeric(roc_int$auc)

auc_int

#Combine the external validation metrics into the matrix with apparent and internal validation metrics
ext_metrics <- c(auc_int, as.numeric(conf_matrix_int$overall['Accuracy']), as.numeric(conf_matrix_int$byClass["Sensitivity"]), as.numeric(conf_matrix_int$byClass["Specificity"]),
                 as.numeric(conf_matrix_int$byClass["Pos Pred Value"]), as.numeric(conf_matrix_int$byClass["Neg Pred Value"]))

app_internal_ext_matrix <- cbind(final_performance_matrix, ext_metrics)
  
app_internal_ext_matrix

##################exporting this matrix##############
app_internal_ext_matrix_export <- as.data.frame(app_internal_ext_matrix)

# 2. Convert to a flextable and format it (e.g., fit to page width)
ext_performance_export <- flextable(app_internal_ext_matrix_export) |> 
  autofit() |> 
  theme_vanilla() # Adds a clean, academic look

# 3. Save it directly as a Word document
save_as_docx(ext_performance_export, path = "~/Desktop/ASMHI/Prediction Modelling/Assessment/Attachments/Q5_Final_Performance.docx")
##################################################

#Plotting ROC curve with ggplot2

roc_data <- data.frame(
  FPR = 1 - roc_int$specificities,
  TPR = roc_int$sensitivities
)

# Extract the AUC value and round it for the label
auc_value <- round(auc(roc_int), 3)
auc_label <- paste("AUC =", auc_value)

# 3. Build the publication-ready plot
ggplot(data = roc_data, aes(x = FPR, y = TPR)) +
  # Add the ROC line (use geom_path, not geom_line, to connect points in order)
  geom_path(color = "#0072B2", linewidth = 1.2) + 
  
  # Add the diagonal reference line for a random classifier
  geom_segment(aes(x = 0, y = 0, xend = 1, yend = 1), 
               linetype = "dashed", color = "gray50", linewidth = 0.8) +
  
  # Add the AUC text annotation
  annotate("text", x = 0.65, y = 0.25, label = auc_label, 
           size = 5.5, fontface = "bold", color = "#333333") +
  
  # Labels and limits
  labs(
    title = "ROC in External Validation",
    x = "False Positive Rate (1 - Specificity)",
    y = "True Positive Rate (Sensitivity)"
  ) +
  coord_fixed(ratio = 1) + # Ensures the plot is perfectly square
  scale_x_continuous(expand = c(0.01, 0.01), breaks = seq(0, 1, by = 0.2)) +
  scale_y_continuous(expand = c(0.01, 0.01), breaks = seq(0, 1, by = 0.2)) +
  
  # Publication-friendly theme
  theme_classic(base_size = 14) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold", margin = margin(b = 15)),
    axis.title.x = element_text(face = "bold", margin = margin(t = 10)),
    axis.title.y = element_text(face = "bold", margin = margin(r = 10)),
    axis.text = element_text(color = "black"),
    axis.line = element_line(color = "black", linewidth = 0.8),
    axis.ticks = element_line(color = "black", linewidth = 0.8),
    plot.margin = margin(20, 20, 20, 20)
  )

#-------------Calculate Calibration---------------------
#first, draw the simplistic binned calibration graph
#first, combine the two into a single dataframe
cal_data_int <- data.frame(
  True_Outcome = y_int, 
  Predicted_Prob = prob_predict_int$Unfavourable 
)

#Create the calibration object
# The formula "True_Outcome ~ Predicted_Prob" tells it what to compare. 
# "cuts = 10" breaks the data into 10 decile bins (standard practice like the Hosmer-Lemeshow test).
cal_plot_int <- calibration(True_Outcome ~ Predicted_Prob, 
                            data = cal_data_int, 
                            cuts = 10, 
                            class = "Favourable")

#cali_bin_int <- calibration(y_int ~ prob_predict_int[,1], cuts = 5, class = 1)

plot(cal_plot_int, main = "Calibration Plot")

#then, re-fit the graph, calculate the calibration statistics (Calibration-at-large/intercept and Slope)
##for this part, val.prob.ci.2() expects 2 purely numerical vectotrs as input
y_int_numeric <- ifelse(y_int == "Unfavourable", 1, 0)

##fitting a logistic regression curve
cal_stat_int <- val.prob.ci.2(prob_predict_int$Unfavourable, y_int_numeric, logistic.cal = TRUE)

cal_stat_int

##Extracting the intercept and slope values

# AUC from calibration object
c_stat_int <- cal_stat_int$stats[["C (ROC)"]]

# Calibration intercept (calibration-in-the-large)
cal_intercept_test <- cal_stat_int$Calibration$Intercept[[2]]

# Calibration slope
cal_slope_test <- cal_stat_int$Calibration$Slope[[2]]

c_stat_int
cal_intercept_test
cal_slope_test










