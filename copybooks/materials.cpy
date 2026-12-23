      * LEGACY-DATA RAG COPILOT - FICTIONAL MATERIAL MASTER COPYBOOK
      * Synthetic COBOL-origin layout consumed by the M0 record parser.
      * One record per line: 107 ASCII bytes, no delimiters, no newline.
      * Offsets are zero-based; the sign is a separate leading character.
       01  MATERIAL-RECORD.
      *     offset  len   field / notes
           05  MAT-NR              PIC X(10).   *> 000-009  zero-padded digits
           05  DESCRIPTION         PIC X(40).   *> 010-049  free text
           05  FAMILY              PIC X(6).    *> 050-055  material family
           05  UOM                 PIC X(4).    *> 056-059  unit of measure
           05  STATUS              PIC X(3).    *> 060-062  lifecycle status
           05  STOCK-QTY           PIC S9(7)V99
               SIGN IS LEADING SEPARATE CHARACTER.
      *                                          *> 063-072  + / - / space + 9 digits
      *                                          *> implied 2 decimals: " 000123456" = 1234.56
           05  UNIT-COST           PIC S9(7)V99
               SIGN IS LEADING SEPARATE CHARACTER.
      *                                          *> 073-082  same amount format as STOCK-QTY
           05  UPDATED-ON          PIC X(8).    *> 083-090  YYYYMMDD
           05  LOCATION            PIC X(6).    *> 091-096  storage location
           05  SUPPLIER            PIC X(10).   *> 097-106  supplier identifier
      * Total record length: 10 + 40 + 6 + 4 + 3 + 10 + 10 + 8 + 6 + 10 = 107.
      * Stock and cost: S9(7)V99 with a separate leading sign ("+", "-", " ").
      * Synthetic data only; this layout is not derived from a real company.
