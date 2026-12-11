#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 6L) {
  stop("Usage: Rscript mice_impute.R train.csv test.csv output_dir seed m maxit", call. = FALSE)
}
if (!requireNamespace("mice", quietly = TRUE) || !requireNamespace("ranger", quietly = TRUE)) {
  stop("Install R packages 'mice' and 'ranger' before running this script.", call. = FALSE)
}
train_path <- args[[1L]]
test_path <- args[[2L]]
out_dir <- args[[3L]]
parse_positive_int <- function(x, name) {
  v <- suppressWarnings(as.numeric(x))
  if (length(v) != 1L || !is.finite(v) || v != floor(v) || v < 1 || v > .Machine$integer.max) {
    stop(name, " must be a positive integer", call. = FALSE)
  }
  as.integer(v)
}
seed <- parse_positive_int(args[[4L]], "seed")
m <- parse_positive_int(args[[5L]], "m")
maxit <- parse_positive_int(args[[6L]], "maxit")

features <- c("neck_to_height_ratio", "age", "post_preoxygenation_spo2", "snoring",
              "chronic_pain", "ciprofol", "junior_clinician_dyad")
binary <- features[4:7]
read_features <- function(path) {
  d <- read.csv(path, check.names = FALSE, na.strings = c("", "NA"),
                stringsAsFactors = FALSE, fileEncoding = "UTF-8")
  if (anyDuplicated(names(d)) || !identical(names(d), features)) {
    stop("Input must contain only the seven predictor columns in the required order: ",
         paste(features, collapse = ", "), call. = FALSE)
  }
  for (col in features) {
    v <- suppressWarnings(as.numeric(d[[col]]))
    if (any(is.na(v) & !is.na(d[[col]])) || any(!is.finite(v) & !is.na(v))) {
      stop("Non-numeric or infinite value in ", col, call. = FALSE)
    }
    if (col %in% binary && any(!is.na(v) & !(v %in% c(0, 1)))) {
      stop("Binary feature ", col, " must contain only 0, 1 or NA", call. = FALSE)
    }
    d[[col]] <- v
  }
  d
}
train <- read_features(train_path)
test <- read_features(test_path)
if (nrow(train) == 0L) stop("Training data are empty", call. = FALSE)
if (any(vapply(train, function(x) all(is.na(x)), logical(1)))) {
  stop("Every training feature needs at least one observed value", call. = FALSE)
}

all_data <- rbind(train, test)
ignore <- c(rep(FALSE, nrow(train)), rep(TRUE, nrow(test)))
constant <- vapply(train, function(x) length(unique(x[!is.na(x)])) == 1L, logical(1))
for (col in names(constant)[constant]) {
  all_data[[col]][is.na(all_data[[col]])] <- train[[col]][which(!is.na(train[[col]]))[1L]]
}
for (col in binary) all_data[[col]] <- factor(all_data[[col]], levels = c(0, 1))

if (!dir.exists(out_dir) && !dir.create(out_dir, recursive = TRUE)) {
  stop("Cannot create output directory", call. = FALSE)
}
write_pair <- function(completed, i) {
  for (col in binary) completed[[col]] <- as.numeric(as.character(completed[[col]]))
  idx_train <- seq_len(nrow(train))
  idx_test <- nrow(train) + seq_len(nrow(test))
  width <- max(2L, nchar(as.character(m)))
  suffix <- sprintf(paste0("%0", width, "d.csv"), i)
  write.csv(completed[idx_train, features, drop = FALSE], file.path(out_dir, paste0("train_", suffix)), row.names = FALSE, na = "")
  write.csv(completed[idx_test, features, drop = FALSE], file.path(out_dir, paste0("test_", suffix)), row.names = FALSE, na = "")
}

if (!anyNA(all_data)) {
  for (i in seq_len(m)) write_pair(all_data, i)
} else {
  pred <- matrix(0L, nrow = length(features), ncol = length(features),
                 dimnames = list(features, features))
  pred[, names(constant)[!constant]] <- 1L
  diag(pred) <- 0L
  missing_target <- vapply(all_data, anyNA, logical(1))
  bad <- names(missing_target)[missing_target & rowSums(pred) == 0L]
  if (length(bad)) {
    stop("Cannot fit random forest for ", paste(bad, collapse = ", "),
         ": no non-constant training predictors are available", call. = FALSE)
  }
  methods <- setNames(ifelse(missing_target, "rf", ""), features)
  imp <- mice::mice(all_data, m = m, maxit = maxit, method = methods,
                    predictorMatrix = pred, ignore = ignore, seed = seed,
                    rfPackage = "ranger", remove.constant = FALSE,
                    remove.collinear = FALSE, printFlag = FALSE)
  for (i in seq_len(m)) {
    completed <- mice::complete(imp, i)
    if (anyNA(completed)) stop("MICE left missing values; review logged events", call. = FALSE)
    write_pair(completed, i)
  }
  if (!is.null(imp$loggedEvents) && nrow(imp$loggedEvents) > 0L) {
    write.csv(imp$loggedEvents, file.path(out_dir, "mice_logged_events.csv"), row.names = FALSE)
    warning("MICE recorded events; inspect mice_logged_events.csv")
  }
}
