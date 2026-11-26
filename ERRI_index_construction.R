#' The code loads the ERRP tracking portfolios and constructs an index out of them 
#' Then the risk premium is calculated by subtracting the market index (S&P 500) from ERRI. 
#' The code requires to have the packages 'IndexConstruction', 'MCS', and 'xts' installed. See install_packages.R

library(IndexConstruction)
library(xts)
library(MCS)
library(parallel)

# Set the wd path to the replication package root:
dat1 = read.csv("output/mimic_ts_df_dai_d.csv")
dat1 = as.xts(dat1[,2:25], order.by = as.Date(dat1[,1]))
dat1 <- dat1[apply(dat1 != 0, 1, any), ]

price1 = as.xts(100 * exp(apply(dat1, 2, cumsum)), order.by = index(dat1))
market1 = as.xts(matrix(10, nrow = dim(price1)[1], ncol = dim(price1)[2]), order.by = index(price1))
names(price1) = 1:24
names(market1) = 1:24

# The 24 columns are 4 specifications x 6 estimation methods, in the order written by the notebook.
ERRI = indexComp(market = market1, price = price1, eval.seq = "all.together",
                 optimum = "local", days.line = switchDates(price = price1, specificDate = 1),
                 start.const = 1, steps = 1, weighting = "equal", weighting.all = "equal")

ERRI_logreturn = diff(log(as.xts(ERRI$results$index, order.by = as.Date(rownames(ERRI$results$index)))))

# ERRI_logreturn does not depend on the market benchmark. Cache it so that changing the
# benchmark below is a merge on this file rather than a rerun of indexComp() above.
write.csv(as.data.frame(ERRI_logreturn), "output/ERRI_logreturn.csv")

# S&P 500 daily level import
dat2 = read.csv("asset_data/market_index_sp500.csv")
dat2 = as.xts(dat2[,2], order.by = as.Date(dat2[,1]))

ERRI_merge = merge(ERRI_logreturn, diff(log(na.locf(dat2))) )
ERRI_merge = na.omit(ERRI_merge)

ERRI_risk_premium = apply.monthly(ERRI_merge[,1] - ERRI_merge[,2], sum)


# #####
# # MCS
# ####
# results show that no more than 5 assets were chosen

print("MCS computation")

# PSOCK cluster: works identically on Windows, macOS and Linux
cl = makeCluster(5, type = "PSOCK")
clusterEvalQ(cl, library(IndexConstruction))
clusterExport(cl, c("market1", "price1"))

ERRI_MCS = parLapply(cl, 1:5, function(i) {
  try(indexComp(market = market1, price = price1, eval.seq = "all.together",
            optimum = "local", days.line = switchDates(price = price1, specificDate = 1),
            start.const = 1, steps = 1, weighting = "equal", weighting.all = "equal", fixed.value = i))
})

stopCluster(cl)

if (any(sapply(ERRI_MCS, inherits, "try-error"))) stop("parLapply worker failed")


ERRI_MCS_loss1 = diff(log(as.xts(ERRI_MCS[[1]]$results$index, order.by = as.Date(rownames(ERRI_MCS[[1]]$results$index)))))
ERRI_MCS_loss2 = diff(log(as.xts(ERRI_MCS[[2]]$results$index, order.by = as.Date(rownames(ERRI_MCS[[2]]$results$index)))))
ERRI_MCS_loss3 = diff(log(as.xts(ERRI_MCS[[3]]$results$index, order.by = as.Date(rownames(ERRI_MCS[[3]]$results$index)))))
ERRI_MCS_loss4 = diff(log(as.xts(ERRI_MCS[[4]]$results$index, order.by = as.Date(rownames(ERRI_MCS[[4]]$results$index)))))
ERRI_MCS_loss5 = diff(log(as.xts(ERRI_MCS[[5]]$results$index, order.by = as.Date(rownames(ERRI_MCS[[5]]$results$index)))))

MCS_loss = cbind(
  ERRI_MCS_loss1 - ERRI_logreturn,
  ERRI_MCS_loss2 - ERRI_logreturn,
  ERRI_MCS_loss3 - ERRI_logreturn,
  ERRI_MCS_loss4 - ERRI_logreturn,
  ERRI_MCS_loss5 - ERRI_logreturn
)
# label the candidates by their number of constituents (fixed.value = 1, ..., 5)
colnames(MCS_loss) = paste0("k=", 1:5)

#seed1 = set.seed(123)
MCS_res = MCSprocedure(na.omit(MCS_loss), alpha = 0.05, B = 10000, seed = 123 )

print(MCS_res)
 
#####
# Table 6: export the Model Confidence Set to LaTeX
# MCSprocedure() reports only the candidates surviving the elimination
#####
mcs_tab = as.data.frame(MCS_res@show)   # @show is a matrix, coerce before using $

# k = number of constituents of each candidate, taken from the column labels set above
mcs_tab$k = as.integer(sub("^k=", "", rownames(mcs_tab)))
mcs_tab = mcs_tab[order(mcs_tab$k), , drop = FALSE]

# MCSprocedure() returns only the candidates surviving at alpha; eliminated ones are
# dropped from the table. In a correct reproduction all five survive.
if (nrow(mcs_tab) < 5) {
  warning("MCS eliminated candidate(s) k = ",
          paste(setdiff(1:5, mcs_tab$k), collapse = ", "),
          ": expected all five to survive.")
}

# MCS p-value column
pval_col = "MCS p-Value"

mcs_rows = paste0(
  mcs_tab$k, " & ",
  formatC(as.numeric(mcs_tab[[pval_col]]),  format = "f", digits = 4), " & ",
  formatC(as.numeric(mcs_tab$Avg.Loss),     format = "e", digits = 2), " \\\\"
)


mcs_caption = paste(
  "Model Confidence Set results for the fixed-$k$ ERRI specifications,",
  "$k = 1, \\dots, 5$.",
  "The results show that the differences in the non-dynamic variants of ERRI are",
  "statistically insignificant. Therefore, ERRI's methodology allows to flexibly",
  "react to recent development, while having a comparable long-run performance",
  "compared to its non-dynamic counterparts."
)

mcs_tex = c(
  "\\begin{table}[htbp]",
  "\\centering",
  paste0("\\caption{", mcs_caption, "}"),
  "\\label{tab:MCS_ERRI_simple}",
  "\\begin{tabular}{@{}lrr@{}}",
  "\\toprule",
  "$k$ & MCS $p$-value & Loss \\\\",
  "\\midrule",
  mcs_rows,
  "\\bottomrule",
  "\\end{tabular}",
  "\\end{table}"
)

if (!dir.exists("output")) dir.create("output", recursive = TRUE)
writeLines(mcs_tex, "output/table6_mcs.tex")
cat("Table 6 written to output/table6_mcs.tex\n")

write.csv(as.data.frame(ERRI_risk_premium), "output/ERRI_risk_premium_sp500.csv")
