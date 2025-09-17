library(shiny)
library(DT)
library(dplyr)
library(stringr)
library(bslib)
library(ggplot2)
library(ggVennDiagram)

# Load the embedded CSV file once
reference_db <- read.csv("surface_database.csv", stringsAsFactors = FALSE)

ui <- fluidPage(
  titlePanel("Check Overlap with Surfaceome Databases"),
  
  sidebarLayout(
    sidebarPanel(
      radioButtons("id_type", "Are you submitting Protein IDs or Gene Symbols?",
                   choices = c("Protein IDs" = "uniprot", "Gene Symbols" = "gene")),
      textAreaInput("id_input", "Paste your IDs (one per line)", rows = 10, placeholder = "E.g., P12345\nQ9XYZ1\n..."),
      actionButton("analyze", "Check Overlap", class = "btn-primary")
    ),
    
    mainPanel(
      tags$h4("Overlap Summary"),
      DTOutput("summaryTable"),
      # adding the tabs at the top of the main window.
      tags$h4("Matching Identifiers"),
      tabsetPanel(
        tabPanel("Surfy", DTOutput("surfyTable")),
        tabPanel("UniProt", DTOutput("uniprotTable")),
        tabPanel("HPA", DTOutput("hpaTable")),
        tabPanel("CSPA", DTOutput("cspaTable")),
        tabPanel("SheddomeDB", DTOutput("sheddomedbTable")),
        tabPanel("Two step enrichment database", DTOutput("EnrichmentTable")),
        tabPanel("EXCESP Database", DTOutput("EXCESPtable")),
        tabPanel("Mass Spec Identification database", DTOutput("MassSpecTable")),
        tabPanel("YLoc", DTOutput("YlocTable")),
        tabPanel("SURFY2", DTOutput("Surfy2Table")),
        tabPanel("Common Default",
                 tags$h4("7-Way Venn Diagram (Surfy, UniProt, HPA, CSPA, SheddomeDB, EXCESP, SurfyTwo)"),
                 plotOutput("vennPlot"),
                 # adding a second venn-diagram
                 tags$hr(),
                 
                 tags$h4("4-Way Venn Diagram (Surfy, Mass Spec, Enrichment Data, YLoc)"),
                 plotOutput("vennPlot4way"),
                 uiOutput("comboTabs4way"),
                 
                 uiOutput("comboSelector"),
                 uiOutput("comboTables"),
        )
      )
    )
  )
)

renderComboTabs <- function(input_ids, venn_data, enable_download = TRUE) {
  combo_results <- lapply(input_ids, function(combo) {
    sets <- unlist(strsplit(combo, "/"))
    ids <- Reduce(intersect, venn_data[sets])
    data.frame(ID = ids, stringsAsFactors = FALSE)
  })
  names(combo_results) <- input_ids
  
  # Generate UI: list of tabPanel()
  combo_tabs <- lapply(input_ids, function(combo) {
    combo_id <- gsub("/", "_", combo)
    tabPanel(
      title = combo,
      DTOutput(paste0("table_", combo_id)),
      if (enable_download) downloadButton(paste0("download_", combo_id), "Download IDs")
    )
  })
  
  list(
    tabs = combo_tabs,
    render_fns = lapply(input_ids, function(combo) {
      combo_id <- gsub("/", "_", combo)
      list(
        table = list(
          id = paste0("table_", combo_id),
          data = combo_results[[combo]]
        ),
        download = if (enable_download) list(
          id = paste0("download_", combo_id),
          data = combo_results[[combo]],
          filename = paste0("overlap_", combo_id, ".csv")
        ) else NULL
      )
    })
  )
}


server <- function(input, output, session) {
  
  observeEvent(input$analyze, {
    req(input$id_input, input$id_type)
    
    # Parse input
    input_ids <- str_trim(unlist(strsplit(input$id_input, "\n")))
    input_ids <- input_ids[input_ids != ""]
    
    # Suffix to use
    suffix <- ifelse(input$id_type == "uniprot", "_uniprot", "_gene")
    
    # Check for overlap in each database
    surfy_col   <- reference_db[[paste0("Surfy", suffix)]]
    uniprot_col <- reference_db[[paste0("Uniprot", suffix)]]
    hpa_col     <- reference_db[[paste0("HPA", suffix)]]
    cspa_col    <- reference_db[[paste0("CSPA", suffix)]]
    sheddomedb_col    <- reference_db[[paste0("SheddomeDB", suffix)]]
      # New database additions
    enrichment_col <- reference_db[[paste0("EnrichmentDatabase", suffix)]]
    excesp_col <- reference_db[[paste0("EXCESP", suffix)]]
    massspex_col <- reference_db[[paste0("MassSpecDatabase", suffix)]]
    yloc_col <- reference_db[[paste0("YLoc", suffix)]]
    surfytwo_col <- reference_db[[paste0("Surfy2", suffix)]]
    
    # Find matches
    surfy_hits   <- input_ids[input_ids %in% surfy_col]
    uniprot_hits <- input_ids[input_ids %in% uniprot_col]
    hpa_hits     <- input_ids[input_ids %in% hpa_col]
    cspa_hits    <- input_ids[input_ids %in% cspa_col]
    sheddomedb_hits    <- input_ids[input_ids %in% sheddomedb_col]
    
    # new database additions
    enrichment_hits <- input_ids[input_ids %in% enrichment_col]
    excesp_hits <- input_ids[input_ids %in% excesp_col]
    massspex_hits <- input_ids[input_ids %in% massspex_col]
    yloc_hits <- input_ids[input_ids %in% yloc_col]
    surfytwo_hits <- input_ids[input_ids %in% surfytwo_col]
    common_hits <- Reduce(intersect, list(surfy_hits, uniprot_hits, hpa_hits, cspa_hits, sheddomedb_hits, enrichment_hits, excesp_hits, massspex_hits, yloc_hits, surfytwo_hits))
    
    # Summary
    summary_df <- data.frame(
      Database = c("Surfy (2886 proteins)", "UniProt (7700 proteins)", "HPA (3750 proteins)", "CSPA (1492 proteins)", "SheddomeDB (481 proteins)", "EnrichmentDatabase (3930 proteins)","EXCESP (997 proteins)","Mass Spec Database (800 proteins)", "YLoc (1241 proteins)", "Surfy 2 (910 proteins)", "Common"),
      Matches = c(length(surfy_hits), length(uniprot_hits), length(hpa_hits), length(cspa_hits), length(sheddomedb_hits), length(enrichment_hits),length(excesp_hits), length(massspex_hits), length(yloc_hits), length(surfytwo_hits), length(common_hits)),
      stringsAsFactors = FALSE
    )
    
    output$summaryTable <- renderDT({
      datatable(summary_df, rownames = FALSE, options = list(dom = 't'))
    })
    
    # Matching results
    output$surfyTable <- renderDT({ datatable(data.frame(Surfy = surfy_hits), extensions = 'Buttons',options = list(dom = 'lBfrtip', pageLength = 10,lengthMenu = c(5, 10, 20, 50, 100, 1000, 2000),buttons = c('csv', 'excel'))) })
    output$uniprotTable <- renderDT({ datatable(data.frame(UniProt = uniprot_hits), extensions = 'Buttons',options = list(dom = 'lBfrtip', pageLength = 10,lengthMenu = c(5, 10, 20, 50, 100, 1000, 2000),buttons = c('csv', 'excel')))})
    output$hpaTable <- renderDT({ datatable(data.frame(HPA = hpa_hits), extensions = 'Buttons',options = list(dom = 'lBfrtip', pageLength = 10,lengthMenu = c(5, 10, 20, 50, 100, 1000, 2000),buttons = c('csv', 'excel'))) })
    output$cspaTable <- renderDT({ datatable(data.frame(CSPA = cspa_hits), extensions = 'Buttons',options = list(dom = 'lBfrtip', pageLength = 10,lengthMenu = c(5, 10, 20, 50, 100, 1000, 2000),buttons = c('csv', 'excel')))})
    output$sheddomedbTable <- renderDT({ datatable(data.frame(SheddomeDB = sheddomedb_hits), extensions = 'Buttons',options = list(dom = 'lBfrtip', pageLength = 10,lengthMenu = c(5, 10, 20, 50, 100, 1000, 2000),buttons = c('csv', 'excel')))})
    
    # new additions
    output$EnrichmentTable <- renderDT({ datatable(data.frame(EnrichmentDatabase = enrichment_hits), extensions = "Buttons", options = list(dom = "lBrfitp", pageLength = 10, lengthMenu = c(5, 10, 20, 50, 100), buttons = c('csv', 'excel')))})
    output$EXCESPtable <- renderDT({ datatable(data.frame(EXCESP = excesp_hits),  extensions = "Buttons", options = list(dom = 'lBfrtip', pageLength = 10, lengthMenu = c(5, 10, 20, 50, 100), buttons = c('csv', 'excel')))})
    output$MassSpecTable <- renderDT({ datatable(data.frame(MassSpec = massspex_hits),  extensions = "Buttons", options = list(dom = 'lBfrtip', pageLength = 10, lengthMenu = c(5, 10, 20, 50, 100), buttons = c('csv', 'excel')))})
    output$YlocTable <- renderDT({ datatable(data.frame(YLoc = yloc_hits),  extensions = "Buttons", options = list(dom = 'lBfrtip', pageLength = 10, lengthMenu = c(5, 10, 20, 50, 100), buttons = c('csv', 'excel')))})
    output$Surfy2Table <- renderDT({ datatable(data.frame(SurfyTwo = surfytwo_hits),  extensions = "Buttons", options = list(dom = 'lBfrtip', pageLength = 10, lengthMenu = c(5, 10, 20, 50, 100), buttons = c('csv', 'excel')))})
    
    venn_data <- list(
      Surfy   = unlist(surfy_hits),
      UniProt = unlist(uniprot_hits),
      HPA     = unlist(hpa_hits),
      CSPA    = unlist(cspa_hits),
      SheddomeDB = unlist(sheddomedb_hits),
      EXCESP = unlist(excesp_hits),
      SurfyTwo = unlist(surfytwo_hits)
    )
    
    
    
    output$vennPlot <- renderPlot({
      ggVennDiagram(venn_data, label_alpha = 0.5, label = "count") +  scale_fill_distiller(palette = "RdBu")
    })
    
    
    
    
    # 4-way Venn data (Surfy, Enrichment Database, MassSpec, YLoc)
    venn_data_4way <- list(
      Surfy = surfy_hits ,
      EnrichmentDatabase = enrichment_hits,
      MassSpec = massspex_hits,
      YLoc = yloc_hits 
    )
    
    # Render 4-way Venn diagram
    output$vennPlot4way <- renderPlot({
      ggVennDiagram(venn_data_4way, label_alpha = 0.5, label = "count") +
        scale_fill_distiller(palette = "RdBu")
    })
    
    venn_data_full <- list(
      Surfy   = unlist(surfy_hits),
      UniProt = unlist(uniprot_hits),
      HPA     = unlist(hpa_hits),
      CSPA    = unlist(cspa_hits),
      SheddomeDB = unlist(sheddomedb_hits),
      EXCESP = unlist(excesp_hits),
      SurfyTwo = unlist(surfytwo_hits), 
      EnrichmentDatabase = enrichment_hits,
      MassSpec = massspex_hits,
      YLoc = yloc_hits
    )
    
    output$comboSelector <- renderUI({
      checkboxGroupInput("selectedSets", "Select Databases for Overlap:",
                         choices = c("Surfy", "UniProt", "HPA", "CSPA", "SheddomeDB", "EXCESP", "SurfyTwo", "EnrichmentDatabase", "MassSpec", "YLoc"),
                         selected = c("Surfy", "UniProt", "HPA", "CSPA", "SheddomeDB", "EXCESP", "SurfyTwo", "EnrichmentDatabase", "MassSpec", "YLoc")
      )
    })
    
    # Render tables and download buttons for selected combinations
    output$comboTables <- renderUI({
      req(input$selectedSets)
      
      selected_sets <- input$selectedSets
      if (length(selected_sets) < 1) return(NULL)
      
      # Get intersection of selected datasets
      selected_data <- venn_data_full[selected_sets]
      overlapping_ids <- Reduce(intersect, selected_data)
      
      output$selectedOverlapTable <- DT::renderDT({
        datatable(data.frame(ID = overlapping_ids), options = list(pageLength = 10))
      })
      
      output$downloadSelectedOverlap <- downloadHandler(
        filename = function() paste0("overlap_", paste(selected_sets, collapse = "_"), ".csv"),
        content = function(file) {
          write.csv(data.frame(ID = overlapping_ids), file, row.names = FALSE)
        }
      )
      
      # Return UI
      tagList(
        tags$h5(paste("Common Identifiers Across:", paste(selected_sets, collapse = ", "))),
        DTOutput("selectedOverlapTable"),
        downloadButton("downloadSelectedOverlap", "Download Overlapping IDs")
      )
    })
})}
shinyApp(ui, server)
