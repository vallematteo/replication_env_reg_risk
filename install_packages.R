# Installs the R packages required by "ERRI_index_construction.R":
# IndexConstruction, MCS, xts. ('parallel' ships with base R.)
# Tested with R 4.3.2.

if (getRversion() != "4.3.2") {
  warning("This script was tested with R 4.3.2; you have ", getRversion())
}

options(repos = c(CRAN = "https://cloud.r-project.org"))

install.packages("remotes")

# CRAN packages, pinned to exact versions -------------------------------
remotes::install_version("MCS", version = "0.2.0", upgrade = "never")
remotes::install_version("xts", version = "0.14.2", upgrade = "never")

# GitHub package: must come from GitHub, CRAN's copy is out of date -----
# ref pins to the commit that builds version 0.2.1 (no tags exist on the repo)
remotes::install_github("SimonTrimborn/IndexConstruction",
                         ref= "3be1444a0e803c65b74206f46f91a9ecdf69e5bf",
                         upgrade = "never")


